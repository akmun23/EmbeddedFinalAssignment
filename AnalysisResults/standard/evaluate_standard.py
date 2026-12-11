#!/usr/bin/env python3
"""Evaluate aligned recording windows through HLS or a class-ID adapter."""

import argparse
import csv
from dataclasses import dataclass
from functools import partial
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
from typing import Callable

if __name__ == "__main__":
    for pool in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[pool] = "1"

import numpy as np
from scipy.stats import binomtest


WORK = Path(__file__).resolve().parent
REPO = WORK.parents[1]
DATASET = REPO / "trainingData_mixed/dataset.npz"
VITIS_INCLUDE = Path(os.environ.get("VITIS_INCLUDE", Path.home() / "Vivado_program/2025.2/Vitis/include"))
MODES = ("unfiltered", "FIR", "IIR")
CLASSES = ("idle", "square", "triangle", "circle", "stroke")
CHANNELS = ("ax", "ay", "az", "gx", "gy", "gz")
SCOPES = (*MODES, "pooled")
CORES = {
    "GeoCNN": ("geometry_features/geometry_features.cpp", "geometry_cnn/geometry_cnn.cpp"),
    "Direct CNN": ("CNN_direct/direct_cnn.cpp",),
    "SNN": ("SNN/SNN.cpp",),
}
HEADERS = {
    "GeoCNN": ("geometry_features/geometry_features_constants.h", "geometry_cnn/geometry_cnn_constants.h"),
    "Direct CNN": ("CNN_direct/model/direct_cnn_constants.h",),
    "SNN": ("SNN/direct_weights.h", "SNN/snn.h"),
}


@dataclass(frozen=True)
class Windows:
    # Each input view is [recording, mode, sample, channel] in MODES order.
    q6: np.ndarray
    q12: np.ndarray
    rates: np.ndarray


@dataclass(frozen=True)
class EvaluationSet:
    windows: Windows
    ids: np.ndarray
    labels: np.ndarray
    metadata: dict


# Return integer class IDs of shape [recording, mode].
Predictor = Callable[[Windows], np.ndarray]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def allowed_input(path):
    return path.resolve()


def work_output(path):
    path = path.resolve()
    if not path.is_relative_to(WORK):
        raise ValueError(f"Outputs must stay under {WORK}")
    return path


def load_evaluation(dataset=DATASET, split="validation"):
    if split not in ("train", "validation"):
        raise ValueError("Only train and validation splits are supported.")
    dataset = allowed_input(dataset)
    start_hash = digest(dataset)
    with np.load(dataset, allow_pickle=False) as data:
        if (tuple(data["classes"]) != CLASSES or tuple(data["channels"]) != CHANNELS
                or set(data["modes"]) != set(MODES)):
            raise ValueError("Unexpected classes, channels, or modes.")
        splits = data["splits"]
        if not set(splits).issubset({"train", "validation"}):
            raise ValueError("This harness requires a training/validation export.")
        mask = splits == split
        if not mask.any() or (split == "validation" and data["training_only"][mask].any()):
            raise ValueError(f"Missing or invalid {split} split.")
        ids = data["recording_ids"][mask]
        labels = data["labels"][mask]
        rates = data["nn_rate_hz"][mask]
        if (len(set(ids)) != len(ids) or labels.dtype.kind not in "iu"
                or np.any((labels < 0) | (labels >= len(CLASSES)))
                or not np.isfinite(rates).all() or np.any(rates <= 0)):
            raise ValueError("Invalid recordings, labels, or sample rates.")
        views = []
        for precision in ("q6", "q12"):
            arrays = [data[f"{mode}_{precision}"] for mode in MODES]
            if any(a.shape != (len(mask), 147, 6) or a.dtype != np.int16 for a in arrays):
                raise ValueError(f"Invalid {precision} window array.")
            views.append(np.stack([a[mask] for a in arrays], axis=1))
    if digest(dataset) != start_hash:
        raise RuntimeError(f"Dataset changed while loading: {dataset}")
    if dataset == DATASET.resolve() and split == "validation" and len(ids) != 299:
        raise ValueError("Expected 299 original validation recordings.")
    return EvaluationSet(Windows(*views, rates), ids, labels, {
        "dataset": str(dataset), "dataset_sha256": start_hash, "split": split,
        "recordings": len(ids), "window_count": len(ids) * len(MODES),
        "classes": CLASSES, "modes": MODES,
    })


def scope_arrays(array):
    for i, mode in enumerate(MODES):
        yield mode, array[:, i]
    yield "pooled", array.ravel()


def accuracy_interval(correct, total):
    # Wilson score interval for a nominal independent binomial sample.
    z = 1.959963984540054
    p = int(correct) / int(total)
    denominator = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denominator
    half = z * (p * (1 - p) / total + z**2 / (4 * total**2))**0.5 / denominator
    return {"correct": int(correct), "total": int(total), "accuracy": p,
            "wilson_95_low": 0.0 if correct == 0 else max(0.0, center - half),
            "wilson_95_high": 1.0 if correct == total else min(1.0, center + half)}


def classification(expected, predicted):
    k = len(CLASSES)
    cm = np.bincount(expected.astype(np.int64) * k + predicted, minlength=k*k).reshape(k, k)
    tp = cm.diagonal()
    actual, called = cm.sum(1), cm.sum(0)

    def ratio(denominator, factor=1):
        return np.divide(factor * tp, denominator, out=np.zeros(k), where=denominator != 0)

    precision, recall, f1 = ratio(called), ratio(actual), ratio(actual + called, 2)
    return {
        **accuracy_interval(cm.trace(), cm.sum()),
        "macro_f1": float(f1.mean()),
        "confusion_matrix": cm.tolist(),
        "per_class": {
            name: {"support": int(actual[i]), "predicted": int(called[i]),
                   "precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i])}
            for i, name in enumerate(CLASSES)
        },
    }


def predict_classes(predictor: Predictor, data: EvaluationSet):
    predictions = np.asarray(predictor(data.windows))
    if (predictions.shape != (len(data.ids), len(MODES)) or predictions.dtype.kind not in "iu"
            or np.any((predictions < 0) | (predictions >= len(CLASSES)))):
        raise ValueError("Adapter must return one valid integer class ID per recording and mode.")
    return predictions


def score_predictions(data, predictions):
    expected = np.broadcast_to(data.labels[:, None], predictions.shape)
    return {
        "by_mode": {mode: classification(y, p)
                    for (mode, y), (_, p) in zip(scope_arrays(expected), scope_arrays(predictions))},
    }


def paired_mcnemar(data, predictions):
    pairs = []
    for (a, pa), (b, pb) in combinations(predictions.items(), 2):
        ca, cb = pa == data.labels[:, None], pb == data.labels[:, None]
        for (mode, x), (_, y) in zip(scope_arrays(ca), scope_arrays(cb)):
            a_only = int(np.count_nonzero(x & ~y))
            b_only = int(np.count_nonzero(~x & y))
            n = a_only + b_only
            pairs.append({"network_a": a, "network_b": b, "mode": mode,
                          "both_correct": int(np.count_nonzero(x & y)),
                          "a_only_correct": a_only, "b_only_correct": b_only,
                          "both_wrong": int(np.count_nonzero(~x & ~y)),
                          "p_exact_two_sided": float(binomtest(a_only, n).pvalue) if n else 1.0})
    return pairs


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def write_csv(path, fields, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def write_evaluation(output, prefix, data, predictions, networks, **metadata):
    comparison = paired_mcnemar(data, predictions)
    bundle = {**data.metadata, **metadata, "networks": networks, "mcnemar_exact": comparison}
    write_json(output / f"{prefix}_summary.json", bundle)
    acc = ("correct", "total", "accuracy", "wilson_95_low", "wilson_95_high")
    write_csv(output / f"{prefix}_summary.csv", ("network", "mode", *acc, "macro_f1"),
              ((name, mode, *(entry[k] for k in (*acc, "macro_f1")))
               for name, result in networks.items() for mode, entry in result["by_mode"].items()))
    per_class = ("support", "predicted", "precision", "recall", "f1")
    write_csv(output / f"{prefix}_per_class.csv", ("network", "mode", "class", *per_class),
              ((name, mode, label, *(scores[k] for k in per_class))
               for name, result in networks.items() for mode, entry in result["by_mode"].items()
               for label, scores in entry["per_class"].items()))
    write_csv(output / f"{prefix}_confusion.csv", ("network", "mode", "actual", "predicted", "count"),
              ((name, mode, CLASSES[i], CLASSES[j], count)
               for name, result in networks.items() for mode, entry in result["by_mode"].items()
               for i, row in enumerate(entry["confusion_matrix"]) for j, count in enumerate(row)))
    paired = ("network_a", "network_b", "mode", "both_correct", "a_only_correct",
              "b_only_correct", "both_wrong", "p_exact_two_sided")
    write_csv(output / f"{prefix}_mcnemar.csv", paired,
              ((row[k] for k in paired) for row in comparison))
    write_csv(output / f"{prefix}_predictions.csv",
              ("network", "mode", "recording_id", "expected", "prediction"),
              ((name, mode, rid, CLASSES[y], CLASSES[pred[i, j]])
               for name, pred in predictions.items() for j, mode in enumerate(MODES)
               for i, (rid, y) in enumerate(zip(data.ids, data.labels))))
    return bundle


def log_command(cmd):
    with (WORK / "LOG.md").open("a") as log:
        log.write(f"\n```bash\n{shlex.join(map(str, cmd))}\n```\n")


def hls_predict(windows, *, name, hls, include, hashes):
    idx = tuple(CORES).index(name)
    files = CORES[name]
    driver = WORK / "hls_infer.cpp"
    driver_hash = digest(driver)
    view = windows.q6 if name == "GeoCNN" else windows.q12
    with tempfile.TemporaryDirectory(prefix="hls-", dir=WORK) as tmp:
        tmp = Path(tmp)
        executable, inputs, outputs = (tmp / f for f in ("infer", "windows.bin", "predictions.bin"))
        view.astype("<i2", copy=False).tofile(inputs)
        compile_cmd = ["g++", "-std=c++14", "-O3", "-Wno-unknown-pragmas", f"-DNETWORK={idx}",
                       "-I", str(include), "-I", str(hls / "CNN_direct/model"),
                       *(str(hls / f) for f in files), str(driver), "-o", str(executable)]
        for cmd in (compile_cmd, [str(executable), str(inputs), str(outputs)]):
            cmd = ["env", f"TMPDIR={tmp}", *cmd]
            log_command(cmd)
            subprocess.run(cmd, check=True, cwd=WORK)
        if hashes != {f: digest(hls / f) for f in hashes} or digest(driver) != driver_hash:
            raise RuntimeError(f"{name} source changed during compilation or inference; rerun.")
        result = np.fromfile(outputs, dtype=np.uint8).reshape(view.shape[:2])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "train"), default="validation")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--vitis-include", type=Path, default=VITIS_INCLUDE)
    parser.add_argument("--output", type=Path, default=WORK / "results")
    args = parser.parse_args()
    output = work_output(args.output)
    include = allowed_input(args.vitis_include)
    if not (include / "ap_int.h").is_file():
        parser.error("--vitis-include must contain ap_int.h")
    data = load_evaluation(args.dataset, args.split)
    output.mkdir(parents=True, exist_ok=True)
    predictions, networks, failures = {}, {}, {}
    for name in CORES:
        try:
            hls = REPO / "VitisFiles/hls"
            hashes = {f: digest(hls / f) for f in (*CORES[name], *HEADERS[name])}
            adapter = partial(hls_predict, name=name, hls=hls, include=include, hashes=hashes)
            predictions[name] = p = predict_classes(adapter, data)
            networks[name] = {"source_sha256": hashes, **score_predictions(data, p)}
            print(name, {m: f"{s['correct']}/{s['total']}" for m, s in networks[name]["by_mode"].items()},
                  flush=True)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            failures[name] = str(exc)
            print(f"{name} failed: {exc}", flush=True)
    write_evaluation(output, f"deployed_{args.split}", data, predictions, networks,
                     method="C++ simulation of deployed fixed-point HLS top functions",
                     driver_sha256=digest(WORK / "hls_infer.cpp"), failures=failures)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
