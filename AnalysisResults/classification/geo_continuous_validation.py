#!/usr/bin/env python3
"""Slide the deployed fixed-point GeoCNN over the full validation recordings.

Run from the repository root after the exporters:
    python AnalysisResults/classification/geo_continuous_validation.py

Per recording and filter path the longest run of the true shape (geometric classes) and the longest run of a wrong
shape are measured. A shape counts as confirmed after THRESHOLD windows in a row. The result is written to
geo_continuous_validation.json next to this file; changed_vs_float counts the windows where the fixed-point
network differs from the floating-point one.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "CNN_geo")]

import geometryCnnModel as fixed
from geometryFeatures import feature_windows
from PCFiles.dataset.training_dataset import Dataset
from trainGeometryClassifier import GEOMETRY_THRESHOLD, GeometryCNN, context_streams, longest_run

DATASET = ROOT / "AnalysisResults/standard/data/trainingData_OAS_v2/dataset.npz"
MODEL = ROOT / "CNN_geo/models/geometry_classifier.npz"
STREAMS = ROOT / "trainingData_mixed"
SHAPES = (1, 2, 3)


def main():
    dataset = Dataset(DATASET)
    model = np.load(MODEL)
    constants = fixed.constants(model, dataset.path)
    validation = dataset.splits == "validation"
    modes = [str(m) for m in dataset.modes]
    with np.load(dataset.path) as arrays:
        rates = dict(zip(dataset.recording_ids, arrays["nn_rate_hz"]))
        streams = context_streams(arrays, set(dataset.recording_ids[validation]), modes, STREAMS)
        windows = np.stack([arrays[f"{m}_q6"][validation] for m in modes], axis=1)
    labels = dict(zip(dataset.recording_ids, dataset.labels))
    net = GeometryCNN()
    net.load_state_dict({k: torch.tensor(model[k]) for k in net.state_dict()})
    net.eval()
    mean, std = model["mean"].reshape(1, 6, 1), model["std"].reshape(1, 6, 1)

    correct = sum(int((fixed.logits(windows[:, j], constants).argmax(1) == dataset.labels[validation]).sum())
                  for j in range(len(modes)))
    runs, wrong, changed, total = [], [], 0, 0
    for rid, (stream, _) in streams.items():
        label = labels[rid]
        for j in range(len(modes)):
            q = np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(stream[j], 147, axis=0).transpose(0, 2, 1))
            fixed_class = fixed.logits(q, constants).argmax(1)
            z = torch.tensor(np.clip((feature_windows(q, np.full(len(q), rates[rid])) - mean) / std, -10, 10)).float()
            with torch.no_grad():
                float_class = net(z).argmax(-1).numpy()
            changed += int((fixed_class != float_class).sum())
            total += len(q)
            if label in SHAPES:
                runs.append(longest_run(fixed_class == label))
            wrong.append(max(longest_run(fixed_class == k) for k in SHAPES if k != label))
    result = {"seed": int(model["seed"]), "validation_correct": correct, "validation_n": int(validation.sum()) * len(modes),
              "continuous_windows": total, "changed_vs_float": changed, "threshold": GEOMETRY_THRESHOLD,
              "geometric_runs": len(runs), "shortest_correct_run": min(runs), "longest_wrong_run": max(wrong),
              "missed": sum(r < GEOMETRY_THRESHOLD for r in runs), "false_shapes": sum(w >= GEOMETRY_THRESHOLD for w in wrong)}
    (HERE / "geo_continuous_validation.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(result)


if __name__ == "__main__":
    main()
