#!/usr/bin/env python3
"""Train final-step gesture models and score them with evaluate_standard."""

import argparse
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import sys
import tarfile
import time

# Limit library pools before loading NumPy, SciPy, or PyTorch.
for pool in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[pool] = "2"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
os.environ["MPLCONFIGDIR"] = str(HERE / ".matplotlib")

import numpy as np
import torch
from torch.nn import functional as F

from evaluate_standard import (
    CLASSES, CORES, DATASET, MODES, REPO, SCOPES, WORK, allowed_input, digest,
    load_evaluation, predict_classes, score_predictions, work_output,
    write_csv, write_evaluation, write_json,
)

sys.path[:0] = [str(REPO), str(REPO / "CNN_geo")]
from CNN_direct.cnn_mlp import StridedIMUCNN
from geometryFeatures import feature_windows, geometry
from trainGeometryClassifier import GeometryCNN, PARTIAL_SHIFTS, WINDOW_SHIFTS, shifted_window
from PCFiles.dataset.imu_hardware_settings import hardware_settings, normalize_q12
from PCFiles.dataset.prepareTrainingMixture import V2_FILES, V2_FOLDER, V2_SHA256, prepare_v2
from PCFiles.dataset.source_sampler import SourceBatchSampler
from PCFiles.dataset.training_dataset import Dataset
from SNN.train_snn_gyro_noise import BETA, DirectSNN, FixedLIF, Q12


ARCHIVE = WORK / "data/gesture-training-data-v2.tar"
FRACTIONS = {"O": 1 / 6, "A": 2 / 3, "S": 1 / 6}
SEEDS = (1, 2, 3)
BATCH_SIZE = 32
LR = 0.003
MIN_LR = 0.0002
WEIGHT_DECAY = 0.001
CLIP_GRAD = 1.0
THREADS = 2
IMPLEMENTATIONS = {
    "GeoCNN": ("GeometryCNN", "CNN_geo/trainGeometryClassifier.py", "CNN_geo/geometryFeatures.py"),
    "Direct CNN": ("StridedIMUCNN", "CNN_direct/cnn_mlp.py"),
    "SNN": ("direct_mix_late_pointwise, float arithmetic", "SNN/train_snn_gyro_noise.py"),
}
SLUGS = {"GeoCNN": "geocnn", "Direct CNN": "direct_cnn", "SNN": "snn"}

# Shared window augmentation. Per training window one draw decides whether it is used as it is (30 %), shifted by
# one of WINDOW_SHIFTS samples (45 %) or cut to a partial gesture by one of PARTIAL_SHIFTS samples (25 %).
# Shifting pads with zero motion in the compensated Q6 units. A geometric gesture of which less than
# VISIBLE_MIN of the path is left in a partial window is labelled stroke. All three networks see the same draws.
PARTIAL_SHARE = 0.25
TOTAL_SHIFT_SHARE = 0.70
VISIBLE_MIN = 0.60
STROKE = CLASSES.index("stroke")
SHIFTS = (*WINDOW_SHIFTS, *PARTIAL_SHIFTS)


class FloatLIF(FixedLIF):
    """Continuous voltage with the deployed architecture's discrete spikes and surrogate."""
    @staticmethod
    def forward(ctx, drive, threshold):
        state = torch.zeros_like(drive[0])
        voltage = torch.empty_like(drive)
        spikes = torch.empty_like(drive)
        for t, current in enumerate(drive.unbind(0)):
            voltage[t] = potential = torch.add(current, state, alpha=BETA / 32768)
            fire = potential >= threshold
            spikes[t] = fire
            state = potential.masked_fill(fire, 0)
        ctx.save_for_backward(voltage, spikes, threshold)
        ctx.drive_dtype = drive.dtype
        return spikes


class FloatDirectSNN(DirectSNN):
    """Reuse the deployed topology and replace the quantization-aware forward."""
    def forward(self, q12):
        x = q12.transpose(1, 2).float().repeat_interleave(2, dim=2) / Q12
        for layer, threshold in zip((self.a, self.b, self.c), self.thresholds()):
            pad = (layer.kernel_size[0] - 1) * layer.dilation[0]
            drive = layer(F.pad(x, (pad, 0))).permute(2, 0, 1).contiguous()
            x = FloatLIF.apply(drive, threshold).permute(1, 2, 0)
        # Linear readout of mean spikes equals mean of the per-tick linear scores.
        return self.readout(x.mean(dim=2))


@dataclass
class TrainingData:
    dataset: Dataset
    sources: np.ndarray
    labels: np.ndarray
    weights: np.ndarray
    rows: np.ndarray

    def sampler(self, seed, steps):
        return SourceBatchSampler(self.sources, FRACTIONS, BATCH_SIZE, steps, seed,
                                  weights=self.weights, labels=self.labels)


def training_data(archive):
    archive = work_output(allowed_input(archive))
    actual = digest(archive)
    if actual != V2_SHA256:
        raise ValueError(f"Archive SHA-256 mismatch: {actual} (expected {V2_SHA256})")
    folder = work_output(archive.parent / V2_FOLDER)
    prepare_v2(folder, archive)
    with tarfile.open(archive) as tar:
        for name in sorted(V2_FILES):
            path = work_output(folder / name)
            with tar.extractfile(f"{V2_FOLDER}/{name}") as member:
                if hashlib.file_digest(member, "sha256").hexdigest() != digest(path):
                    raise ValueError(f"Installed file differs from the verified release: {path}")
    dataset = Dataset(folder / "dataset.npz")
    if (dataset.classes != CLASSES or dataset.window_size != 147 or set(dataset.modes) != set(MODES)
            or set(dataset.splits) != {"train", "validation"} or dataset.mixture["fractions"] != FRACTIONS
            or dataset.mixture["counts"] != {"O": 475, "A": 4000, "S": 2100}):
        raise ValueError("Unexpected v2 training export contract.")
    rows = dataset.splits == "train"
    modes = len(MODES)
    return TrainingData(dataset, np.repeat(dataset.categories[rows], modes),
                        np.repeat(dataset.labels[rows], modes),
                        np.repeat(dataset.sampling_weights[rows], modes), rows)


def geo_features(windows, rates):
    return feature_windows(windows.reshape(-1, 147, 6), np.repeat(rates, windows.shape[1]))


def training_inputs(name, data, device):
    if name == "GeoCNN":
        with np.load(data.dataset.path, allow_pickle=False) as arrays:
            q6 = np.stack([arrays[f"{mode}_q6"][data.rows] for mode in data.dataset.modes], axis=1)
            rates = arrays["nn_rate_hz"][data.rows]
        raw = geo_features(q6, rates)
        mean = raw.mean(axis=(0, 2), keepdims=True)
        std = np.maximum(raw.std(axis=(0, 2), keepdims=True), 0.0001)
        x = np.clip((raw - mean) / std, -10.0, 10.0)
    else:
        raw, labels = data.dataset.load("mixed", "train")
        np.testing.assert_array_equal(labels, data.labels)
        mean, std = None, None
        x = raw
        if name == "Direct CNN":
            x = raw.astype(np.float32) / Q12
            mean = x.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
            std = x.std(axis=(0, 1), dtype=np.float64).astype(np.float32)
            std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
            x = ((x - mean) / std).transpose(0, 2, 1)
    return torch.as_tensor(np.ascontiguousarray(x), device=device), mean, std


def validation_inputs(name, windows, mean, std):
    """The network inputs of the evaluation windows, shape (recordings * modes, ...)."""
    if name == "GeoCNN":
        raw = geo_features(windows.q6, windows.rates)
        return np.clip((raw - mean) / std, -10.0, 10.0)
    x = windows.q12.reshape(-1, 147, 6)
    if name == "Direct CNN":
        x = ((x.astype(np.float32) / Q12 - mean) / std).transpose(0, 2, 1)
    return x


@torch.inference_mode()
def float_logits(model, device, x):
    model.eval()
    out = []
    for start in range(0, len(x), BATCH_SIZE):
        logits = model(torch.as_tensor(np.ascontiguousarray(x[start:start+BATCH_SIZE]), device=device))
        if not torch.isfinite(logits).all():
            raise RuntimeError("The network produced non-finite logits.")
        out.append(logits.cpu())
    return torch.cat(out)


def float_adapter(name, model, device, mean, std):
    def adapter(windows):
        logits = float_logits(model, device, validation_inputs(name, windows, mean, std))
        return logits.argmax(dim=1).numpy().reshape(windows.q12.shape[:2])
    return adapter


class Augmentation:
    """Draws and tables of the shared window augmentation (see the constants above)."""
    def __init__(self, data, geo_stats, device):
        self.device = device
        with np.load(data.dataset.path, allow_pickle=False) as arrays:
            q6 = np.stack([arrays[f"{mode}_q6"][data.rows] for mode in data.dataset.modes], axis=1)
            rates = arrays["nn_rate_hz"][data.rows]
        n, modes = q6.shape[:2]
        flat = q6.reshape(-1, 147, 6)
        flat_rates = np.repeat(rates, modes)
        _, _, mu, k = hardware_settings()
        self.pad_q12 = normalize_q12(np.zeros(6, dtype=np.int64), mu, k)
        # Share of the path that stays visible in the partial windows, from the full 147-point reconstruction.
        pos = np.concatenate([geometry(flat[i:i + 512], flat_rates[i:i + 512]) for i in range(0, len(flat), 512)])
        arc = np.c_[np.zeros(len(pos)), np.cumsum(np.linalg.norm(np.diff(pos, axis=1), axis=2), axis=1)]
        length = np.maximum(arc[:, -1], 1e-12)
        visible = [arc[:, 146 - s] / length if s > 0 else (arc[:, -1] - arc[:, -s]) / length for s in PARTIAL_SHIFTS]
        self.visible = torch.as_tensor(np.stack(visible), device=device, dtype=torch.float32)
        mean, std = geo_stats
        features = [feature_windows(shifted_window(flat, s), flat_rates) for s in SHIFTS]
        self.geo = torch.as_tensor(np.clip((np.stack(features) - mean) / std, -10.0, 10.0),
                                   device=device, dtype=torch.float32)

    @staticmethod
    def draws(seed, steps):
        """(use, window shift, partial shift) per batch element, identical for every network."""
        generator = torch.Generator().manual_seed(seed + 1000)
        for _ in range(steps):
            u = torch.rand(BATCH_SIZE, generator=generator)
            j = torch.randint(len(WINDOW_SHIFTS), (BATCH_SIZE,), generator=generator)
            k = torch.randint(len(PARTIAL_SHIFTS), (BATCH_SIZE,), generator=generator)
            yield u, j, k

    def batch(self, name, x, labels, ix, draw, stats):
        u, j, k = (t.to(self.device) for t in draw)
        partial, shifted = u < PARTIAL_SHARE, u < TOTAL_SHIFT_SHARE
        target = labels[ix]
        geometric = (target > 0) & (target < STROKE)
        target = torch.where(geometric & partial & (self.visible[k, ix] < VISIBLE_MIN), STROKE, target)
        shift = torch.where(partial, torch.as_tensor(PARTIAL_SHIFTS, device=self.device)[k],
                            torch.as_tensor(WINDOW_SHIFTS, device=self.device)[j])
        if name == "GeoCNN":
            table = torch.where(partial, len(WINDOW_SHIFTS) + k, j)
            return torch.where(shifted[:, None, None], self.geo[table, ix], x[ix]), target
        shift = torch.where(shifted, shift, 0)
        window = x[ix]
        steps = torch.arange(147, device=self.device)[None] - shift[:, None]
        inside = (steps >= 0) & (steps < 147)
        pad = torch.as_tensor(self.pad_q12, device=self.device).float()
        if name == "Direct CNN":
            mean, std = (torch.as_tensor(t, device=self.device) for t in stats)
            pad = ((pad / Q12) - mean) / std
            moved = torch.gather(window, 2, steps.clamp(0, 146)[:, None, :].expand(-1, 6, -1))
            return torch.where(inside[:, None, :], moved, pad[None, :, None].to(window.dtype)), target
        moved = torch.gather(window, 1, steps.clamp(0, 146)[:, :, None].expand(-1, -1, 6))
        return torch.where(inside[:, :, None], moved, pad[None, None, :].to(window.dtype)), target


def new_model(name):
    return {"GeoCNN": GeometryCNN, "Direct CNN": StridedIMUCNN, "SNN": FloatDirectSNN}[name]()


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def fit(name, seed, steps, data, x, device, stats=None, augmentation=None, *, benchmark=False, warmup=0, monitor=None):
    torch.manual_seed(seed)
    model = new_model(name).to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=MIN_LR)
    labels = torch.as_tensor(data.labels, device=device, dtype=torch.long)
    sampler = data.sampler(seed, steps)
    stream_hash = hashlib.sha256()
    losses = torch.empty(steps, device=device)
    hits = torch.empty(steps, device=device)
    elapsed_by_step = []
    sync(device)
    start = time.monotonic()
    draws = augmentation.draws(seed, steps) if augmentation is not None else None
    for step, batch in enumerate(sampler, 1):
        stream_hash.update(np.asarray(batch, dtype="<i4").tobytes())
        ix = torch.as_tensor(batch, device=device)
        optimizer.zero_grad(set_to_none=True)
        if augmentation is None:
            inputs, target = x[ix], labels[ix]
        else:
            draw = next(draws)
            for t in draw:
                stream_hash.update(t.numpy().tobytes())
            inputs, target = augmentation.batch(name, x, labels, ix, draw, stats)
        logits = model(inputs)
        loss = F.cross_entropy(logits, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        losses[step - 1] = loss.detach()
        hits[step - 1] = (logits.detach().argmax(dim=1) == target).float().mean()
        if monitor is not None and (step % 96 == 0 or step == steps):
            monitor(step, model)
            model.train()
        if benchmark or step % 96 == 0 or step == steps:
            sync(device)
            elapsed = time.monotonic() - start
            elapsed_by_step.append(elapsed)
            if not benchmark:
                moving_loss = losses[max(0, step-96):step].mean().item()
                print(f"{name} seed {seed} step {step}/{steps} loss {moving_loss:.6f} "
                      f"elapsed {elapsed:.2f}s", flush=True)
    total = time.monotonic() - start
    values = losses.cpu().tolist()
    if not np.isfinite(values).all():
        raise RuntimeError(f"{name} seed {seed} produced non-finite loss.")
    timing = {"training_seconds": total, "seconds_per_step": total / steps}
    if benchmark:
        durations = np.diff(np.r_[0.0, elapsed_by_step])[warmup:]
        timing.update(warmup_steps=warmup, timed_steps=len(durations),
                      mean_seconds_per_step=float(durations.mean()),
                      median_seconds_per_step=float(np.median(durations)),
                      p95_seconds_per_step=float(np.quantile(durations, .95)))
    extra = {"accuracies": hits.cpu().tolist()} if monitor is not None else {}
    return model, {"losses": values, "source_draws": sampler.audit(),
                   "sampler_indices_sha256": stream_hash.hexdigest(), **timing, **extra}


def matched_validation(data):
    evaluation = load_evaluation(DATASET, "validation")
    # Verify the archive holdout against what the HLS harness uses.
    with np.load(data.dataset.path, allow_pickle=False) as arrays:
        val = data.dataset.splits == "validation"
        ids = data.dataset.recording_ids[val]
        lookup = {str(rid): i for i, rid in enumerate(ids)}
        if set(ids) != set(evaluation.ids):
            raise ValueError("Validation recording IDs differ between the exports.")
        row = np.flatnonzero(val)[[lookup[rid] for rid in evaluation.ids]]
        for k, expected in (("labels", evaluation.labels),
                            ("nn_rate_hz", evaluation.windows.rates)):
            np.testing.assert_array_equal(arrays[k][row], expected, err_msg=k)
        for j, mode in enumerate(MODES):
            for q in ("q6", "q12"):
                np.testing.assert_array_equal(arrays[f"{mode}_{q}"][row], getattr(evaluation.windows, q)[:, j],
                                              err_msg=f"{mode}_{q}")
    return evaluation


def summarize(output, runs, evaluation, seeds):
    rows = []
    for name in CORES:
        matching = [run for run in runs if run["network"] == name]
        timings = [run["seconds_per_step"] for run in matching]
        for mode in SCOPES:
            metrics = [run["metrics"]["by_mode"][mode] for run in matching]
            accuracy = [m["accuracy"] for m in metrics]
            rows.append({"network": name, "mode": mode, "seeds": len(matching),
                         "windows_per_seed": metrics[0]["total"], "accuracy_mean": float(np.mean(accuracy)),
                         "accuracy_sample_std": float(np.std(accuracy, ddof=1)) if len(accuracy) > 1 else None,
                         "accuracy_by_seed": {str(run["seed"]): a for run, a in zip(matching, accuracy)},
                         "parameters": matching[0]["parameters"],
                         "seconds_per_step_mean": float(np.mean(timings)),
                         "seconds_per_step_sample_std": float(np.std(timings, ddof=1)) if len(timings) > 1 else None})
    write_json(output / "protocol_summary.json",
               {**evaluation.metadata, "seeds": seeds, "config": runs[0]["config"], "rows": rows})
    fields = (*[k for k in rows[0] if k != "accuracy_by_seed"], *(f"seed_{s}_accuracy" for s in seeds))
    write_csv(output / "protocol_summary.csv", fields,
              ((*(row[k] for k in fields[:-len(seeds)]),
                *(row["accuracy_by_seed"][str(seed)] for seed in seeds)) for row in rows))


def config(args, data, device):
    return {
        "batch_size": BATCH_SIZE, "gradient_updates": args.steps,
        "optimizer": "AdamW", "initial_lr": LR, "min_lr": MIN_LR,
        "lr_schedule": "CosineAnnealingLR after each update", "weight_decay": WEIGHT_DECAY,
        "loss": "cross_entropy", "gradient_norm_clip": CLIP_GRAD,
        "source_fractions": FRACTIONS, "sampler": "SourceBatchSampler with per-source class quotas",
        "training_modes_in_sampler_order": data.dataset.modes,
        "online_augmentation": {"window_shifts": WINDOW_SHIFTS, "partial_shifts": PARTIAL_SHIFTS,
                                "partial_share": PARTIAL_SHARE, "shifted_share": TOTAL_SHIFT_SHARE - PARTIAL_SHARE,
                                "padding": "zero motion in compensated Q6 units", "visible_path_min": VISIBLE_MIN,
                                "label_below": "stroke"}, "checkpoint": "final_step", "device": str(device),
        "torch_version": str(torch.__version__), "intraop_threads": THREADS, "interop_threads": 1,
        "archive_sha256": V2_SHA256, "archive_export_fingerprints": data.dataset.export_fingerprints,
        "source_sha256": {str(p): digest(p) for p in (Path(__file__), WORK / "evaluate_standard.py",
            REPO / "PCFiles/dataset/source_sampler.py", REPO / "PCFiles/dataset/training_dataset.py",
            *(REPO / f for spec in IMPLEMENTATIONS.values() for f in spec[1:]))},
    }


def run_protocol(args, data, device, output):
    settings = config(args, data, device)
    prepared = {}
    for name in CORES:
        print(f"Preparing {name} training inputs", flush=True)
        prepared[name] = training_inputs(name, data, device)
    augmentation = Augmentation(data, prepared["GeoCNN"][1:], device)
    runs = []
    for seed in SEEDS:
        evaluation = None
        predictions, networks = {}, {}
        hashes = set()
        for name in CORES:
            x, mean, std = prepared[name]
            model, history = fit(name, seed, args.steps, data, x, device, (mean, std), augmentation)
            parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
            stem = output / f"{SLUGS[name]}_seed{seed}"
            torch.save({"model_state_dict": model.state_dict(), "seed": seed, "network": name,
                        "classes": CLASSES, "training_config": settings,
                        "mean": torch.from_numpy(mean) if mean is not None else None,
                        "std": torch.from_numpy(std) if std is not None else None}, stem.with_suffix(".pt"))
            if evaluation is None:
                evaluation = matched_validation(data)
            predictions[name] = p = predict_classes(float_adapter(name, model, device, mean, std), evaluation)
            networks[name] = metrics = score_predictions(evaluation, p)
            run = {"network": name, "seed": seed, "architecture": IMPLEMENTATIONS[name][0],
                   "parameters": parameters, "config": settings, "evaluation": evaluation.metadata,
                   **history, "metrics": metrics}
            hashes.add(run["sampler_indices_sha256"])
            write_json(stem.with_suffix(".json"), run)
            runs.append(run)
            print(f"{name} seed {seed} final: " +
                  ", ".join(f"{m} {s['correct']}/{s['total']}" for m, s in metrics["by_mode"].items()),
                  flush=True)
        if len(hashes) != 1:
            raise RuntimeError(f"Unmatched training sampler index streams for seed {seed}.")
        write_evaluation(output, f"float_seed{seed}", evaluation, predictions, networks,
                         method="final-step float PyTorch model", seed=seed)
    summarize(output, runs, evaluation, SEEDS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, default=WORK / "results")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu",
                        help="cpu is the tested, deterministic setting")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--benchmark", action="store_true", help="Run an SNN timing pilot on training only")
    args = parser.parse_args()
    args.steps = args.steps if args.steps is not None else (56 if args.benchmark else None)
    if args.steps is None or args.steps <= (8 if args.benchmark else 0):
        parser.error("Set --steps to the shared budget (more than 8 for a benchmark).")
    output = work_output(args.output)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but PyTorch cannot access it.")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    print(f"PyTorch {torch.__version__}, device {device}, {THREADS} intra-op threads", flush=True)
    data = training_data(args.archive)
    if args.benchmark:
        x, _, _ = training_inputs("SNN", data, device)
        _, timing = fit("SNN", 100, args.steps, data, x, device, benchmark=True, warmup=8)
        write_json(output / "snn_benchmark.json", {"config": {**config(args, data, device), "online_augmentation": None},
                                                   "seed": 100, **timing})
        print({k: v for k, v in timing.items() if k != "losses"}, flush=True)
    else:
        run_protocol(args, data, device, output)


if __name__ == "__main__":
    main()
