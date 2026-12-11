#!/usr/bin/env python3
"""Export full decimated IMU streams and cue-aligned windows for training."""
import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from imu_hardware_settings import (
    CHANNELS, VIVADO_FILES, hardware_settings, normalize_q12, round_q12,
)
from testDataHandler import DEFAULT_CAL
from prepareDataset import (
    cue_windows, filter_fingerprints, preprocess_streams, preprocessing_constants,
    read_adc_rows, recording_quality, write_csv,
)

ROOT = Path(__file__).resolve().parents[2]
CLASSES = ("idle", "square", "triangle", "circle", "stroke")
MODES = ("unfiltered", "FIR", "IIR")
SPLITS = ("train", "validation")
SPLIT_SEED = 42
DEFAULT_IIR_DELAY = 0.20


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def discover(data):
    records, skipped = [], []
    for label in CLASSES:
        folder = data / label
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        for path in sorted(folder.glob("*.csv")):
            rid = f"{label}/{path.stem}"
            meta_path = path.with_suffix(".json")
            if not meta_path.is_file():
                raise ValueError(f"Missing recording metadata: {meta_path}")
            meta = json.loads(meta_path.read_text())
            if meta.get("test_only") or meta.get("dataset") == "independent_test":
                raise ValueError(f"{path}: independent test capture cannot enter training export")
            if meta.get("status") != "accepted":
                skipped.append({"recording_id": rid, "reason": "not accepted"})
                continue
            if meta.get("shape") != label or meta.get("csv") != path.name:
                raise ValueError(f"{path}: metadata does not match recording")
            if not meta.get("session") or "training_only" not in meta:
                raise ValueError(f"{path}: missing recording metadata")
            records.append(dict(path=path, id=rid, label=label, meta=meta))
    if not records:
        raise ValueError("No accepted recordings in the five class folders")
    return records, skipped


def assign_splits(records):
    """Assign original recording groups before expanding the preprocessing modes."""
    rng = np.random.default_rng(SPLIT_SEED)
    groups = {}
    for r in records:
        key = r["meta"].get("original_sha256") or sha256(r["path"])
        groups.setdefault(key, []).append(r)
    for group in groups.values():
        if len({r["label"] for r in group}) != 1:
            raise ValueError("Identical source recording has conflicting labels")
    assignment = dict.fromkeys((r["id"] for r in records), "train")
    for label in CLASSES:
        matching = [group for group in groups.values() if group[0]["label"] == label]
        eligible = [group for group in matching if not any(r["meta"]["training_only"] for r in group)]
        rng.shuffle(eligible)
        target = round(0.30 * sum(map(len, matching)))
        selected = {0: []}
        for group in eligible:
            for count, picked in list(selected.items()):
                reached = count + len(group)
                if reached <= target and reached not in selected:
                    selected[reached] = [*picked, *group]
            if target in selected:
                break
        if target not in selected:
            raise ValueError(f"{label}: cannot assign {target} validation recordings")
        assignment.update({r["id"]: "validation" for r in selected[target]})
    for group in groups.values():
        choices = {assignment[r["id"]] for r in group}
        if len(choices) != 1 or not choices.issubset(SPLITS):
            raise ValueError(f"Missing, invalid or conflicting group split: {group[0]['id']}")
        if choices != {"train"} and any(r["meta"]["training_only"] for r in group):
            raise ValueError(f"Training-only group assigned outside train: {group[0]['id']}")
    for label in CLASSES:
        for split in SPLITS:
            if not any(r["label"] == label and assignment[r["id"]] == split for r in records):
                raise ValueError(f"No {label} recordings in {split}")
    return assignment


def process_record(item):
    """Reset compensation/filter state once per original recording."""
    r, c, b, num, den, decimation, window, iir_delay = item
    path, meta = r["path"], r["meta"]
    with path.open() as f:
        if tuple(next(csv.reader(f))) != ("time_s", *CHANNELS):
            raise ValueError(f"{path}: unexpected CSV header")
        raw = read_adc_rows(f)[:, 1:].astype(np.int16)
    if len(raw) != meta["samples"]:
        raise ValueError(f"{path}: invalid sample count")
    phases = meta["phases"]
    if [p["label"] for p in phases] != ["before", "gesture", "after"]:
        raise ValueError(f"{path}: invalid recording phases")
    lo, hi = phases[1]["first_row"], phases[1]["end_row_exclusive"]
    fs = float(meta["sample_rate_hz"])
    n0 = c["N0"]
    if (not 740 <= fs <= 850 or not n0 <= lo < hi < len(raw)
            or phases[0]["first_row"] != 0 or phases[0]["end_row_exclusive"] != lo
            or phases[2]["first_row"] != hi or phases[2]["end_row_exclusive"] != len(raw)
            or not 2.5 <= (hi-lo)/fs <= 3.2):
        raise ValueError(f"{path}: invalid timing or phase boundaries")
    gesture_near_rail, context_near_rail = recording_quality(raw, lo, hi)
    if gesture_near_rail:
        return {"skipped": {"recording_id": r["id"], "reason": "near-rail gesture samples",
                            "gesture_near_rail": gesture_near_rail, "context_near_rail": context_near_rail}}
    if context_near_rail:
        meta = {**meta, "training_only": True}

    streams, windows, raw_indices, starts = preprocess_windows(
        raw, fs, lo, c, b, num, den, decimation, window, iir_delay)
    if any(w.shape != (window, 6) for w in windows.values()):
        raise ValueError(f"{path}: insufficient post-gesture context for {window} samples")
    return dict(id=r["id"], label=r["label"], path=path, meta=meta, streams=streams,
                windows=windows, raw_indices=raw_indices, starts=starts,
                fs=fs, gesture_bounds=(lo, hi), context_near_rail=context_near_rail)


def preprocess_windows(raw, fs, lo, c, b, num, den, decimation, window, iir_delay):
    """Apply the training export's causal processing and cue alignment."""
    streams = preprocess_streams(raw, c, b, num, den, decimation)
    windows, starts = cue_windows(streams, lo, c["N0"], decimation, window,
                                  (len(b)-1)//2, round(iir_delay*fs))
    raw_indices = np.arange(c["N0"], len(raw), decimation, dtype=np.int64)
    return dict(zip(MODES, streams)), dict(zip(MODES, windows)), raw_indices, dict(zip(MODES, starts))


def saturation_count(x, mu, k):
    rounded = round_q12(x, mu, k)
    return int(np.count_nonzero((rounded < -32768) | (rounded > 32767)))


def export(args):
    decimation, window, mu, k = hardware_settings()
    records, skipped = discover(args.data)
    c, b, num, den = preprocessing_constants(args.calibration)
    print(f"Preprocessing {len(records)} accepted recordings with {args.jobs} workers.", flush=True)
    tasks = ((r,c,b,num,den,decimation,window,DEFAULT_IIR_DELAY) for r in records)
    results = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i, result in enumerate(pool.map(process_record, tasks, chunksize=4), 1):
            if "skipped" in result:
                skipped.append(result["skipped"])
            else:
                results.append(result)
            if i % 25 == 0 or i == len(records):
                print(f"  {i}/{len(records)}", flush=True)
    splits = assign_splits(results)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    for label in CLASSES:
        (output/label).mkdir(exist_ok=True)
    # Refuse stale class files, rather than silently mixing two exports.
    expected_paths = {output/(r["id"]+".npz") for r in results}
    stale = {p for label in CLASSES for p in (output/label).glob("*.npz")} - expected_paths
    if stale:
        raise ValueError(f"Output has {len(stale)} stale recording files; use a clean --output directory")
    combined = {"labels": [], "recording_ids": [], "sessions": [], "splits": [],
                "training_only": [], "sample_rate_hz": [], "nn_rate_hz": [],
                "raw_start_indices": []}
    for m in MODES:
        combined[f"{m}_q6"] = []
        combined[f"{m}_q12"] = []
    manifest = []
    for r in results:
        split = splits[r["id"]]
        label_id = CLASSES.index(r["label"])
        payload = dict(raw_sample_indices=r["raw_indices"],
                       time_s=r["raw_indices"]/r["fs"],
                       channels=np.asarray(CHANNELS), label=np.int64(label_id),
                       class_name=r["label"], split=split, session=r["meta"]["session"],
                       recording_id=r["id"], sample_rate_hz=r["fs"],
                       nn_rate_hz=r["fs"]/decimation,
                       gesture_raw_bounds=r["gesture_bounds"],
                       training_only=bool(r["meta"]["training_only"]),
                       window_starts=np.asarray([r["starts"][m] for m in MODES]),
                       modes=np.asarray(MODES))
        row = dict(recording_id=r["id"], label=r["label"], label_id=label_id,
                   split=split, session=r["meta"]["session"],
                   training_only=bool(r["meta"]["training_only"]),
                   source=r["meta"].get("source", "unknown"),
                   sample_rate_hz=r["fs"], nn_rate_hz=r["fs"]/decimation,
                   samples=len(r["raw_indices"]), window_samples=window,
                   context_near_rail=r["context_near_rail"])
        for m in MODES:
            full_q6 = r["streams"][m]
            full_q12 = normalize_q12(full_q6,mu,k)
            start = r["starts"][m]
            payload[f"{m}_q6"] = full_q6
            payload[f"{m}_q12"] = full_q12
            combined[f"{m}_q6"].append(r["windows"][m])
            combined[f"{m}_q12"].append(full_q12[start:start+window])
            row[f"{m}_window_raw_start"] = int(r["raw_indices"][start])
            row[f"{m}_saturated_window"] = saturation_count(r["windows"][m],mu,k)
            row[f"{m}_saturated_full"] = saturation_count(full_q6,mu,k)
        np.savez_compressed(output/(r["id"]+".npz"), **payload)
        for key,value in (("labels",label_id),("recording_ids",r["id"]),
                          ("sessions",r["meta"]["session"]),("splits",split),
                          ("training_only",bool(r["meta"]["training_only"])),
                          ("sample_rate_hz",r["fs"]),("nn_rate_hz",r["fs"]/decimation),
                          ("raw_start_indices",[row[f"{m}_window_raw_start"] for m in MODES])):
            combined[key].append(value)
        manifest.append(row)
    arrays = {key: np.asarray(value) for key,value in combined.items()}
    # One row and split per recording. Expand the mode axis only after masking by split.
    arrays["mixed_q12"] = np.stack([arrays[f"{mode}_q12"] for mode in MODES], axis=1)
    np.savez_compressed(output/"dataset.npz", **arrays, classes=np.asarray(CLASSES),
                        channels=np.asarray(CHANNELS), modes=np.asarray(MODES),
                        decimation=decimation, window_samples=window)
    write_csv(output/"manifest.csv", manifest)
    report = {"normalization": "hardware", "channels": CHANNELS,
              "modes": {m: {"MU_Q6": mu.tolist(), "K_Q20": k.tolist()} for m in MODES},
              "vhdl_source": str((VIVADO_FILES / "DataHandler/Normalization.vhd").relative_to(ROOT))}
    (output/"normalization.json").write_text(json.dumps(report,indent=2)+"\n")
    config = {"seed": SPLIT_SEED, "split_policy": "70/30 stratified recording-group split",
              "normalization": "hardware",
              "window_samples":window,"decimation":decimation,
              "calibration_path":str(args.calibration),"calibration_sha256":sha256(args.calibration),
              "fir_delay_samples":(len(b)-1)//2,"iir_delay_s_approx":DEFAULT_IIR_DELAY,
              **filter_fingerprints(b, num, den),
              "notes":["Q6 physical units: divide by 64; Q12 normalized units: divide by 4096.",
                       "Unfiltered means compensated, no FIR/IIR; decimation can alias. This is a software comparison path, not a verified raw FPGA NN path.",
                       "Window alignment follows prepareDataset.py; IIR delay is approximate. Full sequences preserve original raw sample indices.",
                       "Floating-point SciPy filter reference matches the mathematical HLS filter; the fixed point FIR/IIR cores give the same integers on all recordings (filterVectors.py --survey), bit-exact RTL equality has not been established by this exporter.",
                       "Legacy reconstructed recordings are training-only.",
                       "Near-rail gesture recordings are excluded and context-only near-rail recordings are training-only.",
                       "Recording-level split may share acquisition sessions across splits; it does not demonstrate session or user generalization."],
              "skipped":skipped}
    (output/"export_config.json").write_text(json.dumps(config,indent=2)+"\n")
    print("\nRecordings per split:")
    for label in CLASSES:
        print(label, {s:sum(r["label"]==label and r["split"]==s for r in manifest) for s in SPLITS})
    for m in MODES:
        print(f"{m} window saturation by split:", {s:round(100*sum(r[f'{m}_saturated_window'] for r in manifest if r['split']==s)/
              (window*6*sum(r['split']==s for r in manifest)),4) for s in SPLITS})
    print(f"\nSaved {len(results)} recordings and dataset.npz to {output}")
    print("mixed_q12 axes: recording, preprocessing mode, time, IMU channel.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT/"Data")
    parser.add_argument("--output", type=Path, default=ROOT/"trainingData_mixed")
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CAL)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("Require a positive worker count")
    if args.output.resolve() == args.data.resolve() or args.data.resolve() in args.output.resolve().parents:
        parser.error("Output must be outside raw Data folder")
    export(args)


if __name__ == "__main__":
    main()
