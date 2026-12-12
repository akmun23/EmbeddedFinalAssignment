#!/usr/bin/env python3
"""Pick one seed per network from the shared protocol by validation accuracy and write the checkpoints the exporters read.

Run after train_protocol.py, from AnalysisResults/standard:
    python select_checkpoints.py --protocol tmp/training --output tmp/selected
The rule is the same for all three networks: the seed with the most correct validation windows,
pooled over raw, FIR and IIR input, and the lowest seed number on a tie. The test set is not read.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SLUGS = {"GeoCNN": "geocnn", "Direct CNN": "direct_cnn", "SNN": "snn"}
CLASS_NAMES = ("idle", "square", "triangle", "circle", "stroke")


def correct(run):
    return sum(m["correct"] for k, m in run["metrics"]["by_mode"].items() if k != "pooled")


SEEDS = (1, 2, 3)
VALIDATION_WINDOWS = 299


def select(protocol, name):
    runs = [json.loads(p.read_text()) for p in sorted(protocol.glob(f"{SLUGS[name]}_seed*.json"))]
    if sorted(r["seed"] for r in runs) != list(SEEDS) or any(r["network"] != name for r in runs):
        raise SystemExit(f"{name}: expected one result for each of seeds {SEEDS} in {protocol}")
    if any(m["total"] != VALIDATION_WINDOWS for r in runs for k, m in r["metrics"]["by_mode"].items() if k != "pooled"):
        raise SystemExit(f"{name}: results are not validation results of {VALIDATION_WINDOWS} windows per path")
    best = max(runs, key=lambda r: (correct(r), -r["seed"]))
    return best["seed"], {r["seed"]: correct(r) for r in runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    chosen = {}
    for name in SLUGS:
        seed, counts = select(args.protocol, name)
        chosen[name] = {"seed": seed, "correct_validation_windows_by_seed": counts}
        ck = torch.load(args.protocol / f"{SLUGS[name]}_seed{seed}.pt", map_location="cpu", weights_only=False)
        state = ck["model_state_dict"]
        if name == "GeoCNN":
            import sys
            sys.path[:0] = [str(REPO / "CNN_geo")]
            from geometryFeatures import CNN_CHANNELS, CNN_TRAJECTORY_INDICES
            from trainGeometryClassifier import GEOMETRY_THRESHOLD, MOTION_THRESHOLD
            np.savez_compressed(
                args.output / "geometry_classifier.npz",
                **{k: v.numpy() for k, v in state.items()},
                mean=ck["mean"].numpy().reshape(6, 1), std=ck["std"].numpy().reshape(6, 1),
                classes=np.array(CLASS_NAMES), seed=seed, architecture="geometry_cnn_compact_v3",
                channels=CNN_CHANNELS,
                confirmation_thresholds=np.array([MOTION_THRESHOLD, GEOMETRY_THRESHOLD, GEOMETRY_THRESHOLD,
                                                  GEOMETRY_THRESHOLD, MOTION_THRESHOLD]),
                trajectory_indices=CNN_TRAJECTORY_INDICES, feature_points=16, window_samples=147)
        elif name == "Direct CNN":
            folder = args.output / "strided_12_experiment"
            folder.mkdir(exist_ok=True)
            torch.save({"model_state_dict": state, "num_channels": 6, "model_input_channels": 8,
                        "magnitude_features": "squared_sum_of_standardized_axes", "architecture": "strided",
                        "hidden_channels": 12, "num_classes": 5, "window_size": 147, "class_names": CLASS_NAMES,
                        "pool_bins": 4, "seed": seed}, folder / "imu_cnn.pt")
            np.savez(folder / "preprocessing.npz", mean=ck["mean"].numpy(), std=ck["std"].numpy(),
                     class_names=np.array(CLASS_NAMES), channels=np.arange(6),
                     magnitude_features="squared_sum_of_standardized_axes", seed=seed)
        else:
            config = ck["training_config"]
            torch.save({"model": state, "seed": seed, "steps": config["gradient_updates"],
                        "settings": {"recipe": "shared protocol", "steps": config["gradient_updates"],
                                     "batch_size": config["batch_size"]}}, args.output / "snn.pt")
    (args.output / "selection.json").write_text(json.dumps(chosen, indent=2) + "\n")
    print(json.dumps(chosen, indent=2))


if __name__ == "__main__":
    main()
