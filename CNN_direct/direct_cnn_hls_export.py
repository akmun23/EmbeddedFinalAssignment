#!/usr/bin/env python3
"""Verify and export the direct CNN as a fixed-point HLS reference package.

Run from the repository root with the CNN training environment:
    python CNN_direct/direct_cnn_hls_export.py

The script evaluates only the fixed FIR validation recordings. It checks the
folded floating-point reference against PyTorch and verifies the deployed
fixed-point format before exporting constants and validation vectors.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch

import cnn_mlp as base
from Data_extraction import CLASSES, DATA_PATH, load_data


ROOT = Path(__file__).resolve().parents[1]
RESULTS = base.RESULTS
STRIDED_RESULTS = RESULTS / "strided_12_experiment"
DEFAULT_CHECKPOINT = STRIDED_RESULTS / "imu_cnn.pt"
DEFAULT_PREPROCESSING = STRIDED_RESULTS / "preprocessing.npz"
DEFAULT_OUTPUT = ROOT / "VitisFiles" / "hls" / "CNN_direct" / "model"
DEFAULT_METADATA_OUTPUT = ROOT / ".build" / "direct_cnn_hls" / "export_metadata.json"
Q12_SCALE = 4096
NORM_FRACTION_BITS = 24
NORM_COEFFICIENT_BITS = 32
ACCUMULATOR_BITS = 56
MAGNITUDE_FEATURES = "squared_sum_of_standardized_axes"
CLASS_NAMES = tuple(name for name, _ in sorted(CLASSES.items(), key=lambda item: item[1]))


@dataclass(frozen=True)
class FixedFormat:
    bits: int
    integer_bits: int

    @property
    def fraction_bits(self):
        return self.bits - self.integer_bits

    @property
    def label(self):
        return f"{self.bits}:{self.integer_bits}"


ACTIVATION = FixedFormat(24, 9)
WEIGHT = FixedFormat(12, 3)
WEIGHT_CANDIDATES = (WEIGHT, FixedFormat(14, 3), FixedFormat(16, 3), FixedFormat(18, 3))
STRIDED_CHANNELS = 12
CONVOLUTION_STRIDES = (4, 2, 2)
POOL_BINS = 4


def round_shift(values, shift):
    """Signed round-to-nearest, ties away from zero, then arithmetic shift."""
    values = np.asarray(values, dtype=np.int64)
    if shift < 0:
        return values << -shift
    if shift == 0:
        return values
    magnitude = (np.abs(values) + (1 << (shift - 1))) >> shift
    return np.where(values < 0, -magnitude, magnitude)


def signed_limits(bits):
    return -(1 << (bits - 1)), (1 << (bits - 1)) - 1


def quantize_signed(values, bits, fraction_bits):
    low, high = signed_limits(bits)
    scaled = np.rint(np.asarray(values, dtype=np.float64) * (1 << fraction_bits))
    saturations = int(np.count_nonzero((scaled < low) | (scaled > high)))
    quantized = np.clip(scaled, low, high).astype(np.int64)
    return quantized, saturations


def load_validation(checkpoint_path, preprocessing_path, dataset_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("magnitude_features") != MAGNITUDE_FEATURES:
        raise ValueError("Checkpoint is not marked as using squared magnitudes. Retrain with the current cnn_mlp.py first.")
    if (checkpoint.get("architecture") != "strided"
            or checkpoint.get("hidden_channels") != STRIDED_CHANNELS
            or checkpoint.get("model_input_channels") != 8
            or checkpoint.get("num_channels") != 6
            or checkpoint.get("pool_bins") != POOL_BINS
            or tuple(checkpoint.get("class_names", ())) != CLASS_NAMES):
        raise ValueError("Expected the 12-channel strided checkpoint with the current input and class ordering.")

    with np.load(preprocessing_path, allow_pickle=False) as data:
        if str(data["magnitude_features"].item()) != MAGNITUDE_FEATURES:
            raise ValueError("Preprocessing file does not describe the squared-magnitude input transform.")
        mean = data["mean"].astype(np.float32)
        std = data["std"].astype(np.float32)
        channels = tuple(data["channels"].tolist())
    if (mean.shape != (6,) or std.shape != (6,) or not np.isfinite(mean).all()
            or not np.isfinite(std).all() or np.any(std <= 0)):
        raise ValueError("Expected six finite channel means and positive standard deviations.")
    if channels != tuple(range(6)):
        raise ValueError(f"Expected AX, AY, AZ, GX, GY, GZ channel order, got {channels}.")

    recordings, labels, metadata = load_data(dataset_path)
    labels = np.asarray(labels, dtype=np.int32)
    _, validation_indices = base.fixed_source_split(metadata)
    validation_indices = validation_indices[
        metadata["preprocessing_modes"][validation_indices] == base.VALIDATION_MODE]
    if not len(validation_indices):
        raise ValueError("The fixed FIR validation split is empty.")
    windows, targets = base.make_dataset(recordings, labels, validation_indices)
    raw_q12_float = windows.astype(np.float64) * Q12_SCALE
    raw_q12 = np.rint(raw_q12_float)
    if np.max(np.abs(raw_q12_float - raw_q12)) > 1e-3:
        raise ValueError("Dataset windows cannot be represented as exact signed Q12 inputs.")
    if np.any(raw_q12 < -32768) or np.any(raw_q12 > 32767):
        raise ValueError("Dataset Q12 input is outside signed int16 range.")
    raw_q12 = raw_q12.astype(np.int16)

    model = base.StridedIMUCNN(channels=STRIDED_CHANNELS)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    standardized = ((raw_q12.astype(np.float32) / Q12_SCALE) - mean) / std
    model_input = torch.from_numpy(np.ascontiguousarray(standardized.transpose(0, 2, 1)))
    with torch.no_grad():
        torch_logits = model(model_input).cpu().numpy().astype(np.float32)
    return mean, std, raw_q12, targets, standardized, model, torch_logits


def fold_conv_batch_norm(conv, batch_norm):
    weight = conv.weight.detach().cpu().numpy().astype(np.float64)
    bias = (np.zeros(conv.out_channels, dtype=np.float64) if conv.bias is None
            else conv.bias.detach().cpu().numpy().astype(np.float64))
    gamma = batch_norm.weight.detach().cpu().numpy().astype(np.float64)
    beta = batch_norm.bias.detach().cpu().numpy().astype(np.float64)
    running_mean = batch_norm.running_mean.detach().cpu().numpy().astype(np.float64)
    running_var = batch_norm.running_var.detach().cpu().numpy().astype(np.float64)
    scale = gamma / np.sqrt(running_var + batch_norm.eps)
    folded_weight = (weight * scale[:, None, None]).astype(np.float32)
    folded_bias = (beta + (bias - running_mean) * scale).astype(np.float32)
    return folded_weight, folded_bias


def extract_folded_parameters(model):
    expected = (
        (model.features[0], model.features[1], 8, STRIDED_CHANNELS, 7, 3, 4),
        (model.features[3], model.features[4], STRIDED_CHANNELS, STRIDED_CHANNELS, 5, 2, 2),
        (model.features[6], model.features[7], STRIDED_CHANNELS, STRIDED_CHANNELS, 5, 2, 2),
    )
    folded = []
    for conv, batch_norm, in_channels, out_channels, kernel, padding, stride in expected:
        if (conv.in_channels != in_channels or conv.out_channels != out_channels
                or conv.kernel_size != (kernel,) or conv.padding != (padding,)
                or conv.stride != (stride,) or batch_norm.num_features != out_channels):
            raise ValueError("CNN convolution/BatchNorm architecture differs from the HLS exporter contract.")
        folded.append(fold_conv_batch_norm(conv, batch_norm))
    if (model.average_pool.output_size != POOL_BINS
            or model.classifier.in_features != STRIDED_CHANNELS * (POOL_BINS + 1)
            or model.classifier.out_features != len(CLASS_NAMES)):
        raise ValueError("CNN pooling or classifier architecture differs from the HLS exporter contract.")
    dense_weight = model.classifier.weight.detach().cpu().numpy().astype(np.float32)
    dense_bias = model.classifier.bias.detach().cpu().numpy().astype(np.float32)
    return (*folded, dense_weight, dense_bias)


def append_squared_magnitude_numpy(inputs):
    parts = [inputs]
    parts.extend((
        np.square(inputs[:, :3]).sum(axis=1, keepdims=True),
        np.square(inputs[:, 3:6]).sum(axis=1, keepdims=True),
    ))
    return np.concatenate(parts, axis=1).astype(np.float32)


def conv_float(inputs, weight, bias, padding, stride):
    padded = np.pad(inputs, ((0, 0), (0, 0), (padding, padding)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, weight.shape[2], axis=2)
    windows = windows[:, :, ::stride, :]
    return (np.einsum("nclk,ock->nol", windows, weight, optimize=True)
            + bias[None, :, None]).astype(np.float32)


def adaptive_average_pool(inputs, output_size):
    length = inputs.shape[2]
    outputs = []
    for index in range(output_size):
        start = (index * length) // output_size
        end = ((index + 1) * length + output_size - 1) // output_size
        outputs.append(inputs[:, :, start:end].mean(axis=2))
    return np.stack(outputs, axis=2)


def float_reference(inputs, parameters):
    values = append_squared_magnitude_numpy(inputs.transpose(0, 2, 1))
    convolutions = parameters[:-2]
    for (weight, bias), padding, stride in zip(
            convolutions, (3, 2, 2), CONVOLUTION_STRIDES):
        values = np.maximum(conv_float(values, weight, bias, padding, stride), 0)
    pooled_average = adaptive_average_pool(values, POOL_BINS)
    pooled_maximum = values.max(axis=2, keepdims=True)
    values = np.concatenate((pooled_average, pooled_maximum), axis=2).reshape(len(values), -1)
    dense_weight, dense_bias = parameters[-2:]
    return (values @ dense_weight.T + dense_bias).astype(np.float32)


def standardise_fixed(raw_q12, mean, std, activation_format, norm_fraction_bits):
    activation_fraction_bits = activation_format.fraction_bits
    if norm_fraction_bits <= activation_fraction_bits:
        raise ValueError("Normalization coefficient precision must exceed activation fractional precision.")
    scale = 1.0 / (Q12_SCALE * std.astype(np.float64))
    offset = -mean.astype(np.float64) / std.astype(np.float64)
    scale_unclipped = np.rint(scale * (1 << norm_fraction_bits))
    offset_unclipped = np.rint(offset * (1 << norm_fraction_bits))
    coefficient_low, coefficient_high = signed_limits(NORM_COEFFICIENT_BITS)
    coefficient_saturations = int(
        np.count_nonzero((scale_unclipped < coefficient_low) | (scale_unclipped > coefficient_high))
        + np.count_nonzero((offset_unclipped < coefficient_low) | (offset_unclipped > coefficient_high)))
    scale_q = np.clip(scale_unclipped, coefficient_low, coefficient_high).astype(np.int64)
    offset_q = np.clip(offset_unclipped, coefficient_low, coefficient_high).astype(np.int64)
    raw = raw_q12.astype(np.int64).transpose(0, 2, 1)
    standardized = round_shift(
        raw * scale_q[None, :, None] + offset_q[None, :, None],
        norm_fraction_bits - activation_fraction_bits,
    )
    low, high = signed_limits(activation_format.bits)
    axis_saturation = int(np.count_nonzero((standardized < low) | (standardized > high)))
    standardized = np.clip(standardized, low, high)
    accel_squared = np.square(standardized[:, :3]).sum(axis=1, keepdims=True)
    gyro_squared = np.square(standardized[:, 3:6]).sum(axis=1, keepdims=True)
    accel_q = round_shift(accel_squared, activation_fraction_bits)
    gyro_q = round_shift(gyro_squared, activation_fraction_bits)
    magnitude = np.concatenate((accel_q, gyro_q), axis=1)
    magnitude_saturation = int(np.count_nonzero((magnitude < low) | (magnitude > high)))
    magnitude = np.clip(magnitude, low, high)
    return (np.concatenate((standardized, magnitude), axis=1).astype(np.int64),
            scale_q, offset_q, {
                "normalization_coefficients": coefficient_saturations,
                "standardized_axes": axis_saturation,
                "squared_magnitudes": magnitude_saturation,
            })


def quantize_layer(weight, bias, activation_format, weight_format):
    q_weight, weight_saturation = quantize_signed(
        weight, weight_format.bits, weight_format.fraction_bits)
    bias_scale = 1 << (activation_format.fraction_bits + weight_format.fraction_bits)
    scaled_bias = np.rint(bias.astype(np.float64) * bias_scale)
    low, high = signed_limits(ACCUMULATOR_BITS)
    bias_saturation = int(np.count_nonzero((scaled_bias < low) | (scaled_bias > high)))
    q_bias = np.clip(scaled_bias, low, high).astype(np.int64)
    return q_weight, q_bias, weight_saturation, bias_saturation


def accumulator_overflows(values):
    low, high = signed_limits(ACCUMULATOR_BITS)
    return int(np.count_nonzero((values < low) | (values > high)))


def required_accumulator_bits(weight, bias, activation_bits):
    """Bound each layer's MAC sum over every representable signed activation."""
    max_activation_magnitude = 1 << (activation_bits - 1)
    reduction_axes = tuple(range(1, weight.ndim))
    absolute_weight_sums = np.abs(weight.astype(np.int64)).sum(axis=reduction_axes)
    absolute_bounds = (
        absolute_weight_sums * max_activation_magnitude
        + np.abs(bias.astype(np.int64))
    )
    max_bound = int(np.max(absolute_bounds))
    return max(2, max_bound.bit_length() + 1)


def requantize_activation(accumulator, weight_format, activation_format):
    values = round_shift(accumulator, weight_format.fraction_bits)
    values = np.maximum(values, 0)
    _, high = signed_limits(activation_format.bits)
    saturations = int(np.count_nonzero(values > high))
    return np.minimum(values, high).astype(np.int64), saturations


def conv_fixed(inputs, weight, bias, padding, stride):
    padded = np.pad(inputs, ((0, 0), (0, 0), (padding, padding)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, weight.shape[2], axis=2)
    windows = windows[:, :, ::stride, :]
    accumulator = np.einsum(
        "nclk,ock->nol", windows, weight, dtype=np.int64, optimize=True)
    accumulator += bias[None, :, None]
    return accumulator


def dense_fixed(inputs, weight, bias):
    return np.einsum("ni,oi->no", inputs, weight, dtype=np.int64, optimize=True) + bias[None, :]


def adaptive_average_pool_fixed(inputs, output_size):
    length = inputs.shape[2]
    outputs = []
    for index in range(output_size):
        start = (index * length) // output_size
        end = ((index + 1) * length + output_size - 1) // output_size
        total = inputs[:, :, start:end].sum(axis=2)
        outputs.append((total + (end - start) // 2) // (end - start))
    return np.stack(outputs, axis=2).astype(np.int64)


def pool_fixed(inputs, output_size):
    averages = adaptive_average_pool_fixed(inputs, output_size)
    maxima = inputs.max(axis=2, keepdims=True)
    return np.concatenate((averages, maxima), axis=2)


def run_fixed_candidate(raw_q12, mean, std, parameters, activation_format, weight_format, norm_fraction_bits):
    activation_fraction_bits = activation_format.fraction_bits
    q_input, scale_q, offset_q, saturations = standardise_fixed(
        raw_q12, mean, std, activation_format, norm_fraction_bits)
    layer_parameters = parameters[:-2]
    dense_weight, dense_bias = parameters[-2:]
    quantized_layers = [
        quantize_layer(weight, bias, activation_format, weight_format)
        for weight, bias in (*layer_parameters, (dense_weight, dense_bias))
    ]
    layer_names = [f"conv{index + 1}" for index in range(len(layer_parameters))] + ["dense"]
    quantized = {}
    layer_accumulator_bits = {}
    counts = dict(saturations)
    for name, (q_weight, q_bias, weight_sat, bias_sat) in zip(
            layer_names, quantized_layers, strict=True):
        quantized[f"{name}_weight"] = q_weight
        quantized[f"{name}_bias"] = q_bias
        counts[f"{name}_weight_saturations"] = weight_sat
        counts[f"{name}_bias_saturations"] = bias_sat
        counts[f"{name}_accumulator_overflows"] = 0
        if name != "dense":
            counts[f"{name}_activation_saturations"] = 0
        layer_accumulator_bits[name] = required_accumulator_bits(
            q_weight, q_bias, activation_format.bits)

    def activate(accumulator, layer):
        counts[f"{layer}_accumulator_overflows"] += accumulator_overflows(accumulator)
        values, clipped = requantize_activation(accumulator, weight_format, activation_format)
        counts[f"{layer}_activation_saturations"] += clipped
        return values

    values = q_input
    for index in range(len(layer_parameters)):
        layer = f"conv{index + 1}"
        values = activate(
            conv_fixed(values, quantized[f"{layer}_weight"], quantized[f"{layer}_bias"],
                       (3, 2, 2)[index], CONVOLUTION_STRIDES[index]),
            layer,
        )
    pooled = pool_fixed(values, POOL_BINS).reshape(len(values), -1)
    q_dense_weight, q_dense_bias = quantized["dense_weight"], quantized["dense_bias"]
    logits_acc = dense_fixed(pooled, q_dense_weight, q_dense_bias)
    counts["dense_accumulator_overflows"] += accumulator_overflows(logits_acc)
    logits = logits_acc.astype(np.float64) / (
        1 << (activation_fraction_bits + weight_format.fraction_bits))
    predictions = logits_acc.argmax(axis=1)
    overflow_free = sum(value for key, value in counts.items()
                        if key.endswith("_accumulator_overflows")) == 0
    no_saturation = sum(value for key, value in counts.items()
                        if not key.endswith("_accumulator_overflows")) == 0
    return {
        "predictions": predictions,
        "logits": logits,
        "counts": counts,
        "overflow_free": overflow_free,
        "no_saturation": no_saturation,
        "scale_q": scale_q,
        "offset_q": offset_q,
        "quantized": quantized,
        "layer_accumulator_bits": layer_accumulator_bits,
    }


def choose_fixed_candidate(raw_q12, mean, std, parameters, float_predictions):
    attempts = []
    result = None
    selected_format = None
    for candidate_format in WEIGHT_CANDIDATES:
        candidate = run_fixed_candidate(
            raw_q12, mean, std, parameters, ACTIVATION, candidate_format, NORM_FRACTION_BITS)
        agreement = float(np.mean(candidate["predictions"] == float_predictions))
        attempts.append((candidate_format, agreement, candidate["counts"]))
        result = candidate
        if agreement == 1.0 and candidate["no_saturation"] and candidate["overflow_free"]:
            selected_format = candidate_format
            break
    return result, selected_format, attempts


def c_array(values):
    values = np.asarray(values)
    if values.ndim == 1:
        return "{" + ", ".join(str(int(value)) for value in values) + "}"
    return "{\n" + ",\n".join("    " + c_array(row) for row in values) + "\n}"


def read_order(weight, lanes=4):
    """(out, in, k) conv weights in the HLS read order [lane group][tap][input channel][lane], flattened."""
    o, i, k = weight.shape
    return np.asarray(weight).reshape(o // lanes, lanes, i, k).transpose(0, 3, 2, 1).reshape(-1)


def write_constants(output_path, result, activation_format, weight_format, norm_fraction_bits):
    quantized = result["quantized"]
    if np.abs(result["scale_q"]).max() >= 2**17:
        raise ValueError("The standardisation scale needs more than 18 bits: it no longer fits one DSP48 port.")
    conv_shapes = [quantized[f"conv{index}_weight"].shape for index in range(1, 4)]
    header = f"""// Generated by CNN_direct/direct_cnn_hls_export.py; do not edit.
#pragma once
#include <ap_int.h>

#define DIRECT_STRIDED_MODEL 1
#define DIRECT_ACTIVATION_BITS {activation_format.bits}
#define DIRECT_ACTIVATION_FRACTION_BITS {activation_format.fraction_bits}
#define DIRECT_WEIGHT_FRACTION_BITS {weight_format.fraction_bits}
#define DIRECT_NORMALIZATION_FRACTION_BITS {norm_fraction_bits}
#define DIRECT_CONV1_ACCUMULATOR_BITS {result["layer_accumulator_bits"]["conv1"]}
#define DIRECT_CONV2_ACCUMULATOR_BITS {result["layer_accumulator_bits"]["conv2"]}
#define DIRECT_CONV3_ACCUMULATOR_BITS {result["layer_accumulator_bits"]["conv3"]}
#define DIRECT_DENSE_ACCUMULATOR_BITS {result["layer_accumulator_bits"]["dense"]}

// Inputs are Q12 AX, AY, AZ, GX, GY, GZ. Standardize each axis first,
// using round_shift(raw * scale + offset, NORM_FRAC - ACTIVATION_FRAC),
// then append accel and gyro sums of squares in that order.
static const ap_int<18> DIRECT_INPUT_SCALE_Q[6] = {c_array(result["scale_q"])};
static const ap_int<{NORM_COEFFICIENT_BITS}> DIRECT_INPUT_OFFSET_Q[6] = {c_array(result["offset_q"])};
// Conv weights flat in read order: [group of 4 output channels][tap][input channel][output channel in the group].
static const ap_int<{weight_format.bits}> DIRECT_CONV1_WEIGHT[{conv_shapes[0][0]} * {conv_shapes[0][2]} * {conv_shapes[0][1]}] =
{c_array(read_order(quantized["conv1_weight"]))};
static const ap_int<{ACCUMULATOR_BITS}> DIRECT_CONV1_BIAS[{conv_shapes[0][0]}] =
{c_array(quantized["conv1_bias"])};
static const ap_int<{weight_format.bits}> DIRECT_CONV2_WEIGHT[{conv_shapes[1][0]} * {conv_shapes[1][2]} * {conv_shapes[1][1]}] =
{c_array(read_order(quantized["conv2_weight"]))};
static const ap_int<{ACCUMULATOR_BITS}> DIRECT_CONV2_BIAS[{conv_shapes[1][0]}] =
{c_array(quantized["conv2_bias"])};
static const ap_int<{weight_format.bits}> DIRECT_CONV3_WEIGHT[{conv_shapes[2][0]} * {conv_shapes[2][2]} * {conv_shapes[2][1]}] =
{c_array(read_order(quantized["conv3_weight"]))};
static const ap_int<{ACCUMULATOR_BITS}> DIRECT_CONV3_BIAS[{conv_shapes[2][0]}] =
{c_array(quantized["conv3_bias"])};
static const ap_int<{weight_format.bits}> DIRECT_DENSE_WEIGHT[5][{quantized["dense_weight"].shape[1]}] =
{c_array(quantized["dense_weight"])};
static const ap_int<{ACCUMULATOR_BITS}> DIRECT_DENSE_BIAS[5] =
{c_array(quantized["dense_bias"])};
// Class IDs: 0 idle, 1 square, 2 triangle, 3 circle, 4 stroke.
"""
    output_path.write_text(header, encoding="utf-8")


def write_vectors(output_dir, raw_q12, fixed_result):
    output_dir.mkdir(parents=True, exist_ok=True)
    fixed_predictions = fixed_result["predictions"].astype(np.int32)
    np.savetxt(output_dir / "validation_input_q12.txt",
               raw_q12.reshape(len(raw_q12), -1), fmt="%d")
    np.savetxt(output_dir / "validation_expected_fixed.txt",
               fixed_predictions, fmt="%d")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--preprocessing", type=Path, default=DEFAULT_PREPROCESSING)
    parser.add_argument("--dataset", type=Path, default=DATA_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--metadata-output", type=Path, default=DEFAULT_METADATA_OUTPUT)
    args = parser.parse_args()
    for path in (args.checkpoint, args.preprocessing):
        if not path.is_file():
            parser.error(f"Required file not found: {path}")

    mean, std, raw_q12, labels, standardized, model, torch_logits = load_validation(
        args.checkpoint, args.preprocessing, args.dataset)
    parameters = extract_folded_parameters(model)
    numpy_logits = float_reference(standardized, parameters)
    float_error = float(np.max(np.abs(numpy_logits - torch_logits)))
    float_agreement = float(np.mean(numpy_logits.argmax(axis=1) == torch_logits.argmax(axis=1)))
    if float_error > 1e-4 or float_agreement != 1.0:
        raise RuntimeError(
            f"Folded float reference differs from PyTorch: max logit error={float_error:.6g}, "
            f"prediction agreement={float_agreement:.2%}.")
    print(f"Folded float reference: max logit error {float_error:.6g}; predictions match PyTorch.")

    float_predictions = torch_logits.argmax(axis=1)
    result, selected_weight_format, attempts = choose_fixed_candidate(
        raw_q12, mean, std, parameters, float_predictions)

    if result is None or selected_weight_format is None:
        last_counts = attempts[-1][2]
        mismatch_indices = np.flatnonzero(result["predictions"] != float_predictions)
        details = []
        for index in mismatch_indices[:5]:
            float_order = np.argsort(torch_logits[index])
            fixed_order = np.argsort(result["logits"][index])
            float_margin = torch_logits[index, float_order[-1]] - torch_logits[index, float_order[-2]]
            fixed_margin = result["logits"][index, fixed_order[-1]] - result["logits"][index, fixed_order[-2]]
            details.append(
                f"window {index}, label={labels[index]}, float={float_predictions[index]} "
                f"(margin {float_margin:.6g}), fixed={result['predictions'][index]} "
                f"(margin {fixed_margin:.6g})")
        for fmt, candidate_agreement, _ in attempts[:-1]:
            print(f"Weight format {fmt.label}: {candidate_agreement:.2%} agreement; "
                  f"trying higher precision.")
        attempt_summary = ", ".join(
            f"{fmt.label}: {agreement:.2%}" for fmt, agreement, _ in attempts)
        raise RuntimeError(
            f"Fixed-point validation failed at all weight formats ({attempt_summary}); "
            f"last counts={last_counts}. Mismatches: {'; '.join(details) or 'none'}")
    agreement = 1.0
    for fmt, candidate_agreement, _ in attempts[:-1]:
        print(f"Weight format {fmt.label}: {candidate_agreement:.2%} agreement; "
              f"trying higher precision.")
    if selected_weight_format != WEIGHT:
        print(f"Using {selected_weight_format.label} weights to preserve all validation predictions.")

    args.output.mkdir(parents=True, exist_ok=True)
    write_constants(
        args.output / "direct_cnn_constants.h", result, ACTIVATION,
        selected_weight_format, NORM_FRACTION_BITS)
    write_vectors(args.output, raw_q12, result)
    metadata = {
        "checkpoint": str(args.checkpoint.resolve()),
        "preprocessing": str(args.preprocessing.resolve()),
        "dataset": str(args.dataset.resolve()),
        "validation_mode": base.VALIDATION_MODE,
        "validation_windows": len(labels),
        "class_names": CLASS_NAMES,
        "architecture": "strided",
        "hidden_channels": STRIDED_CHANNELS,
        "convolution_strides": CONVOLUTION_STRIDES,
        "pool_bins": POOL_BINS,
        "input_q_format": "signed Q12 int16, AX AY AZ GX GY GZ",
        "input_feature_order": "standardized axes, accel squared magnitude, gyro squared magnitude",
        "activation_format": ACTIVATION.label,
        "weight_format": selected_weight_format.label,
        "normalization_fraction_bits": NORM_FRACTION_BITS,
        "accumulator_bits": ACCUMULATOR_BITS,
        "layer_accumulator_bits": result["layer_accumulator_bits"],
        "rounding": "runtime shifts: nearest ties away from zero; stored parameters: np.rint ties to even",
        "float_folded_max_logit_error": float_error,
        "float_folded_prediction_agreement": float_agreement,
        "fixed_agreement": agreement,
        "fixed_accuracy": float(np.mean(result["predictions"] == labels)),
        "fixed_max_logit_error": float(np.max(np.abs(result["logits"] - torch_logits))),
        "fixed_numeric_counts": result["counts"],
    }
    args.metadata_output.parent.mkdir(parents=True, exist_ok=True)
    args.metadata_output.write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"A={ACTIVATION.label}, W={selected_weight_format.label}, validation agreement={agreement:.2%}.")
    print(f"Exported constants and validation vectors to {args.output}")
    print(f"Export metadata written to {args.metadata_output}")


if __name__ == "__main__":
    main()
