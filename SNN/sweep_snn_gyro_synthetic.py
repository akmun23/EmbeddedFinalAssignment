#!/usr/bin/env python3
"""CPU sweep of deployed SNN: six gyro noise levels x two synthetic fractions.

Use the shared direct-input model and test preprocessing.
Defaults to 12 concurrent processes, two logical
CPUs per process. Keeps the original O:A ratio of 1:4 among non-synthetic draws.
Each model starts from scratch. Selection uses validation only. Test recordings
are preprocessed once, never used for training or checkpoint selection.
"""
import os
# Set before importing NumPy/PyTorch; each worker is also CPU-affinity limited.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_var] = "2"
import argparse
import csv
import json
import math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from train_snn_gyro_noise import (
    BETA, CLASSES, MODES, ROOT, DirectSNN, accuracy, augment_gyro, confusion,
    predict, prepare_test, verify_integer,
)


# Set inter-op threads only once per spawned process, even with multiple jobs.
_worker_initialized = False


def atomic_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def train_trial(task):
    global _worker_initialized
    from PCFiles.dataset.training_dataset import Dataset
    from PCFiles.dataset.source_sampler import SourceBatchSampler
    from PCFiles.dataset.imu_hardware_settings import hardware_settings

    a, noise, synthetic, cores, folder, test_path = task
    os.sched_setaffinity(0, set(cores))
    torch.set_num_threads(a.threads)
    if not _worker_initialized:
        torch.set_num_interop_threads(1)
        _worker_initialized = True
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cpu")
    rng = torch.Generator(device=device).manual_seed(a.seed + 100000)
    folder.mkdir(parents=True, exist_ok=False)
    d = Dataset(a.dataset)
    if d.window_size != 147 or tuple(d.classes) != CLASSES or tuple(d.channels) != ("ax", "ay", "az", "gx", "gy", "gz"):
        raise ValueError("Dataset does not match the deployed SNN contract.")
    if d.mixture is None:
        raise ValueError("Expected the repository O/A/S release dataset.")
    dec, window, hw_mu, hw_gain = hardware_settings()
    norm = d.normalization["modes"]["FIR"]
    mu, gain = np.asarray(norm["MU_Q6"]), np.asarray(norm["K_Q20"])
    if window != d.window_size or dec != d.decimation or not np.array_equal(mu, hw_mu) or not np.array_equal(gain, hw_gain):
        raise ValueError("Training export and hardware normalization/timing disagree.")
    mu = torch.as_tensor(mu[3:], dtype=torch.float64)
    gain = torch.as_tensor(gain[3:], dtype=torch.float64)
    if torch.any(gain == 0):
        raise ValueError("Zero gyro normalization gain.")
    train = d.splits == "train"
    if np.any(d.training_only[~train]) or np.any(d.categories[~train] != "O"):
        raise ValueError("Generated examples outside the training split.")
    # Maintain original 1:4 O:A ratio; replace proportional O and A draws.
    frac = {"O": (1-synthetic)/5, "A": 4*(1-synthetic)/5, "S": synthetic}
    raw, labels = d.load("mixed", "train")
    tx = torch.from_numpy(raw)
    labels = labels.astype(np.int64)
    ty = torch.from_numpy(labels)
    sources = np.repeat(d.categories[train], len(d.modes))
    weights = np.repeat(d.sampling_weights[train], len(d.modes))
    val = {m: d.load(m, "validation") for m in MODES}
    model = DirectSNN().to(device)
    assert sum(p.numel() for p in model.parameters()) == 14208
    verify_integer(model, val["FIR"][0], device)
    settings = dict(architecture="direct_mix_late_pointwise", parameters=14208,
                    seed=a.seed, epochs=a.epochs, steps=a.steps, batch_size=a.batch_size,
                    noise=noise, granularity="sample", fractions=frac, device="cpu",
                    threads=a.threads, logical_cpus=cores, beta_q15=BETA,
                    dataset_fingerprints=d.export_fingerprints)
    atomic_json(folder/"settings.json", settings)
    opt = torch.optim.Adam(model.parameters(), lr=.003, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=3e-5)
    history, best_key = [], None
    best_path = folder/"best.pt"
    first_eligible = min(a.epochs-1, max(4, math.ceil(a.epochs*.6)-1))
    with (folder/"training.log").open("w", buffering=1) as log:
        for epoch in range(1, a.epochs+1):
            start = time.monotonic()
            model.train()
            sampler = SourceBatchSampler(sources, frac, a.batch_size, a.steps,
                                         a.seed*100003+epoch, weights=weights, labels=labels)
            total = torch.zeros((), device=device)
            for ix in sampler:
                x = augment_gyro(tx[ix], noise, mu, gain, rng, "sample")
                y = ty[ix]
                opt.zero_grad(set_to_none=True)
                scores, rate = model(x)
                loss = F.cross_entropy((scores/294).float(), y)
                (loss+1e-4*rate).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
                opt.step()
                total += loss.detach()
            sched.step()
            cm = {m: confusion(y, predict(model, x, device, a.batch_size)) for m,(x,y) in val.items()}
            two = cm["FIR"] + cm["IIR"]
            recall = two.diagonal()/two.sum(1)
            row = dict(epoch=epoch, loss=float(total.item()/a.steps), accuracy=accuracy(two),
                       square=float(recall[1]), triangle=float(recall[2]),
                       by_mode={m: accuracy(z) for m,z in cm.items()},
                       seconds=time.monotonic()-start)
            history.append(row)
            tail = history[-5:]
            key = (min(min(r["square"],r["triangle"]) for r in tail),
                   sum(r["accuracy"] for r in tail)/len(tail), -epoch)
            if epoch-1 >= first_eligible and (best_key is None or key > best_key):
                best_key = key
                torch.save(dict(model=model.state_dict(), epoch=epoch, settings=settings), best_path)
            atomic_json(folder/"history.json", history)
            log.write(f"{epoch:03d}/{a.epochs:03d} loss={row['loss']:.4f} validation FIR/IIR={row['accuracy']:.2%} ({row['seconds']:.1f}s)\n")
    torch.save(dict(model=model.state_dict(), epoch=a.epochs, settings=settings), folder/"last.pt")
    ck = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(ck["model"])
    verify_integer(model, val["FIR"][0], device)
    # Only open independent test arrays AFTER model/epoch selection.
    with np.load(test_path, allow_pickle=False) as data:
        y = data["labels"]
        verify_integer(model, data["FIR"], device)
        results = {m: float(np.mean(predict(model, data[m], device, a.batch_size)==y)) for m in MODES}
    results["FIR/IIR"] = (results["FIR"] + results["IIR"])/2
    results["all modes"] = sum(results[m] for m in MODES)/3
    result = dict(noise=noise, synthetic=synthetic, selected_epoch=ck["epoch"],
                  validation=history[ck["epoch"]-1]["accuracy"], recordings=len(y), **results)
    atomic_json(folder/"test_results.json", result)
    return result


def main():
    from PCFiles.dataset.training_dataset import DEFAULT_DATASET, ensure_dataset
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--test-data", type=Path, default=ROOT/"TestData/raw")
    parser.add_argument("--out", type=Path, default=ROOT/".build/snn-gyro-synthetic-sweep")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--noise", type=float, choices=[i/10 for i in range(6)], help="Run one selected gyro-noise level")
    parser.add_argument("--synthetic", type=float, choices=[1/3,1/2], help="Run one selected synthetic fraction")
    a = parser.parse_args()
    if not 1 <= a.workers <= 12 or min(a.threads,a.epochs,a.steps,a.batch_size)<1:
        parser.error("Workers must be 1..12 and other integer counts positive.")
    if not hasattr(os, "sched_getaffinity"):
        parser.error("This script requires Linux CPU affinity support.")
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) < a.workers*a.threads:
        parser.error(f"Only {len(cpus)} logical CPUs are available; {a.workers*a.threads} required. Reduce --workers or --threads.")
    a.out = a.out.resolve()
    if a.out.exists() and any(a.out.iterdir()):
        parser.error(f"Output directory is not empty: {a.out}; choose a new --out.")
    a.out.mkdir(parents=True, exist_ok=True)
    a.dataset = ensure_dataset(a.dataset)  # download at most once, before spawning
    a.test_data = a.test_data.resolve()
    # Preprocess once, without any model involvement; workers do not read this
    # cache until after training and validation-only selection.
    test, labels, _ = prepare_test(a.test_data, 1)
    test_path = a.out/"test_windows.npz"
    np.savez(test_path, labels=labels, **test)
    if len(labels)!=500:
        print(f"Warning: expected 500 test recordings, found {len(labels)}.", file=sys.stderr)
    combos = [(i/10,s) for s in (1/3,1/2) for i in range(6) if (a.noise is None or i/10==a.noise) and (a.synthetic is None or s==a.synthetic)]
    results, failures = [], []
    # Process jobs in waves so CPU affinity allocations never overlap, even
    # when a user requests fewer than 12 workers or jobs finish at different times.
    from concurrent.futures import as_completed
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("spawn")) as pool:
        for start in range(0,len(combos),a.workers):
            wave = combos[start:start+a.workers]
            futures = {}
            for slot,(noise,syn) in enumerate(wave):
                cores = cpus[slot*a.threads:(slot+1)*a.threads]
                folder = a.out/f"synthetic{round(syn*100):02d}_noise{round(noise*100):02d}"
                task = (a,noise,syn,cores,folder,test_path)
                futures[pool.submit(train_trial,task)] = (noise,syn)
            for future in as_completed(futures):
                noise,syn = futures[future]
                try:
                    results.append(future.result())
                except Exception as exc:
                    failures.append(dict(noise=noise,synthetic=syn,error=repr(exc)))
                atomic_json(a.out/"sweep_results.json",dict(results=sorted(results,key=lambda r:(r["noise"],r["synthetic"])),failures=failures))
    lookup = {(r["noise"],r["synthetic"]):r for r in results}
    columns = ("FIR", "IIR", "unfiltered", "FIR/IIR", "all modes")
    with (a.out/"sweep_results.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["noise_percent","synthetic_percent",*columns])
        for noise,syn in sorted(combos):
            r=lookup.get((noise,syn))
            writer.writerow([round(noise*100), round(syn*100,4), *([r[m] for m in columns] if r else [""]*len(columns))])
    print(f"{'Gyro noise':>12} {'Synthetic':>11}"+"".join(f"{m:>13}" for m in columns))
    print("-"*90)
    for noise,syn in sorted(combos):
        r=lookup.get((noise,syn))
        print(f"{noise:>12.0%} {syn:>11.1%}"+ ("".join(f"{r[m]:>13.2%}" for m in columns) if r else " FAILED"))
    if failures:
        for f in failures:
            print(f"Failed: noise={f['noise']:.0%}, synthetic={f['synthetic']:.1%}: {f['error']}",file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
