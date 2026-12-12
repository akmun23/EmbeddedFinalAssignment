#!/usr/bin/env python3
"""Repeat the selected training runs and log loss and accuracy on the training batches and on the validation windows.

The runs use the code, seeds and sampler draws of train_protocol.py. After every 96 updates the cross-entropy and the
accuracy on the 897 validation windows (299 recordings in the raw, FIR and IIR version) are computed in evaluation mode.
Evaluation does not touch the training state, so every run ends in the weights of the stored checkpoint. This is
checked and the script stops if a weight differs.

    python AnalysisResults/standard/training_curves.py --checkpoints tmp/retrain
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import train_protocol as tp
from evaluate_standard import CORES, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, required=True,
                        help="folder of the *_seed*.pt files written by train_protocol.py")
    parser.add_argument("--output", type=Path, default=tp.WORK / "results/training_curves.json")
    args = parser.parse_args()
    torch.set_num_threads(tp.THREADS)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cpu")
    data = tp.training_data(tp.ARCHIVE)
    prepared = {name: tp.training_inputs(name, data, device) for name in CORES}
    augmentation = tp.Augmentation(data, prepared["GeoCNN"][1:], device)
    evaluation = tp.matched_validation(data)
    labels = torch.as_tensor(np.broadcast_to(evaluation.labels[:, None], evaluation.windows.q12.shape[:2])
                             .reshape(-1).copy(), dtype=torch.long)
    steps = 2880
    out = {"steps": steps, "interval": 96, "validation_windows": len(labels), "runs": {}}
    selection = json.loads((tp.WORK / "tmp/selected/selection.json").read_text())
    for name in CORES:
        for seed in (selection[name]["seed"],):
            x, mean, std = prepared[name]
            val_x = tp.validation_inputs(name, evaluation.windows, mean, std)
            trace = {"step": [], "validation_loss": [], "validation_accuracy": []}

            def monitor(step, model):
                logits = tp.float_logits(model, device, val_x)
                trace["step"].append(step)
                trace["validation_loss"].append(F.cross_entropy(logits, labels).item())
                trace["validation_accuracy"].append((logits.argmax(1) == labels).float().mean().item())

            model, history = tp.fit(name, seed, steps, data, x, device, (mean, std), augmentation, monitor=monitor)
            stored = torch.load(args.checkpoints / f"{tp.SLUGS[name]}_seed{seed}.pt", map_location="cpu",
                                weights_only=False)["model_state_dict"]
            for key, value in model.state_dict().items():
                if not torch.equal(value, stored[key]):
                    raise RuntimeError(f"{name} seed {seed}: weight {key} differs from the stored checkpoint")
            losses = np.asarray(history["losses"])
            hits = np.asarray(history["accuracies"])
            out["runs"][f"{name}|{seed}"] = {
                **trace, "training_loss": [float(losses[max(0, i - 96):i].mean()) for i in trace["step"]],
                "training_accuracy": [float(hits[max(0, i - 96):i].mean()) for i in trace["step"]]}
            print(f"{name} seed {seed}: weights equal the checkpoint, final validation loss "
                  f"{trace['validation_loss'][-1]:.4f}", flush=True)
    write_json(args.output, out)


if __name__ == "__main__":
    main()
