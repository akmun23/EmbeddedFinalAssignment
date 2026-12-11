#!/usr/bin/env python3
"""Record labelled IMU gestures in guided batches with stationary context."""

import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import select
import sys
import termios
import time
import tty

import numpy as np

from IMUProtocol import Decoder, measure_sample_rate, open_serial

DATA_DIR = Path(__file__).resolve().parents[2] / "Data"
TEST_DIR = DATA_DIR.parent / "TestData"
SHAPES = {b"1": "idle", b"2": "square", b"3": "triangle", b"4": "circle", b"5": "stroke"}
CSV_COLUMNS = ("time_s", "ax", "ay", "az", "gx", "gy", "gz")
CAPTURE_SECONDS = 3.0
PHASES = (("settle", 1), ("before", 2), ("gesture", CAPTURE_SECONDS), ("after", 1))


def counters(decoder):
    return tuple(getattr(decoder, k) for k in ("crc_errors", "missing", "duplicates", "resets", "discarded_bytes"))


def quality(rows, rate, elapsed, shape):
    x = np.asarray(rows, dtype=float)
    a = x[:784, :3] * 0.000122
    g = x[:784, 3:] * 0.00875
    variation = float(np.sqrt(np.mean(np.sum((a - a.mean(0))**2, axis=1))))
    rotation = float(np.sqrt(np.mean(np.sum(g**2, axis=1))))
    clipping = float(np.mean(np.abs(x) >= 32700))
    if abs(len(x) / elapsed / rate - 1) > .10:
        return "Unexpected capture rate; check UART."
    if not .8 <= np.linalg.norm(a.mean(0)) <= 1.2:
        return "Initial acceleration is not near 1g. Check raw mode and sensor."
    if shape != "idle" and (variation > .05 or rotation > 8):
        return "IMU moved during initialization. Hold still during WAIT."
    if clipping > .001:
        return "Sensor clipping. Repeat with gentler motion."
    return None


def save_capture(folder, shape, rows, rate, cues, repetition, protocol, session, *, test=False, warning=None):
    folder = folder / shape
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{shape}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    path = folder / (name + ".csv")
    phases = [
        dict(label=label, first_row=lo, end_row_exclusive=hi,
             cue_time_s=cue, end_time_s=hi / rate, synthetic=False)
        for label, lo, hi, cue in cues
    ]
    metadata = dict(shape=shape, session=session, repetition=repetition,
                    status="accepted", source="guided_real", training_only=False,
                    csv=path.name, sample_rate_hz=rate, samples=len(rows),
                    protocol=protocol, sequence_verified=protocol == "crc",
                    phases=phases, time_basis="sample index / measured rate; cues aligned to UART batches")
    if test:
        metadata.update(dataset="independent_test", test_only=True, quality_warning=warning)
    sidecar = path.with_suffix(".json")
    tmp = path.with_suffix(".csv.tmp")
    try:
        with tmp.open("x", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(CSV_COLUMNS)
            writer.writerows((f"{i/rate:.6f}", *v) for i, v in enumerate(rows))
        with sidecar.open("x") as f:
            f.write(json.dumps(metadata, indent=2) + "\n")
        tmp.rename(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        if not path.exists():
            sidecar.unlink(missing_ok=True)
        raise
    print(f"Saved {path.name} ({len(rows)} raw samples)", flush=True)


def accepted_count(folder, shape):
    count = 0
    for p in (folder / shape).glob("*.csv"):
        if not p.with_suffix(".json").is_file():
            continue
        m = json.loads(p.with_suffix(".json").read_text())
        if m.get("status") == "accepted" and m.get("shape") == shape and m.get("csv") == p.name:
            count += 1
    return count


def record_captures(port, keyboard, folder, rate, repetitions, *, session, test=False):
    decoder = Decoder()
    phases = (("settle", 1), ("before", 4), ("gesture", CAPTURE_SECONDS), ("after", 4)) if test else PHASES
    lengths = [round(rate * seconds) for _, seconds in phases]
    shape = None
    trial = 0
    phase = 0
    count = 0
    rows, cues = [], []
    started = last_sample = time.monotonic()
    baseline = None

    def begin():
        nonlocal phase, count, rows, cues, baseline, started, last_sample
        phase, count, rows, cues = 0, 0, [], []
        baseline = counters(decoder)
        started = last_sample = time.monotonic()
        print(f"\a[{trial+1}/{repetitions}] WAIT - hold IMU still in starting pose", flush=True)

    while True:
        readable, _, _ = select.select([port, keyboard], [], [], .25)
        if keyboard in readable:
            key = os.read(keyboard, 1).lower()
            if key in (b"", b"q"):
                return
            if key in SHAPES and shape is None:
                shape = SHAPES[key]
                trial = accepted_count(folder, shape)
                if trial >= repetitions:
                    print(f"{shape}: {trial}/{repetitions} recordings already complete.", flush=True)
                    shape = None
                else:
                    print(f"{shape}: {trial}/{repetitions} recordings complete.", flush=True)
                    begin()
            elif key == b"\x1b" and shape is not None:
                shape = None
                print("Batch cancelled; completed recordings kept.", flush=True)
        if shape is not None and time.monotonic() - last_sample > 2:
            raise ValueError("No valid IMU samples for two seconds. Check board/serial connection.")
        if port not in readable:
            continue
        chunk = port.read(min(port.in_waiting or 1, 65536))
        samples = [f.values for f in decoder.feed(chunk) if not f.reset]
        if samples:
            last_sample = time.monotonic()
        # One USB batch can straddle a phase boundary. All rows are retained,
        # and the cue is issued when the boundary is reached in sample order.
        for sample in samples:
            if shape is None:
                break
            if phase:
                rows.append(sample)
            count += 1
            if count != lengths[phase]:
                continue
            count = 0
            phase += 1
            if phase == 1:
                started = time.monotonic()
                cues.append(("before", 0, lengths[1], 0.0))
            elif phase == 2:
                cues.append(("gesture", len(rows), len(rows)+lengths[2], time.monotonic()-started))
                print(f"\a[{trial+1}/{repetitions}] GO - {'hold naturally; small movements allowed, no deliberate shape' if shape == 'idle' else 'draw ONE ' + shape}", flush=True)
            elif phase == 3:
                cues.append(("after", len(rows), len(rows)+lengths[3], time.monotonic()-started))
                print("\aWAIT - stop and hold still", flush=True)
            else:
                current = counters(decoder)
                issue = ("Stream continuity error." if current != baseline else
                         quality(rows, rate, time.monotonic()-started, shape))
                if issue:
                    print(f"Rejected: {issue} Repeating {trial+1}/{repetitions}.", flush=True)
                else:
                    save_capture(folder, shape, rows, rate, cues, trial+1, "crc", session, test=test, warning=issue)
                    trial += 1
                if trial == repetitions:
                    print(f"Batch complete: {repetitions} {shape} recordings. Choose next shape.", flush=True)
                    shape = None
                else:
                    begin()


def record_fpga_tests(args):
    sys.path.insert(0, str(DATA_DIR.parent / "PCFiles/gui"))
    from recording import Recording, HISTORY
    from stream import capture_serial

    root = TEST_DIR / "fpga"
    def count(shape):
        return sum(1 for path in (root / shape).glob("*.npz")
                   if Recording.load(path).metadata.get("test_only") is True)

    try:
        while True:
            print(f"Independent FPGA test | {root}")
            print(" | ".join(f"{key.decode()} {shape}: {count(shape)}/{args.repetitions}"
                             for key, shape in SHAPES.items()))
            key = input("Select shape (q quit): ").strip().lower().encode()
            if key == b"q":
                return 0
            if key not in SHAPES:
                continue
            shape = SHAPES[key]
            folder = root / shape
            folder.mkdir(parents=True, exist_ok=True)
            for trial in range(count(shape), args.repetitions):
                print(f"[{trial+1}/{args.repetitions}] {shape}: WAIT. Hold still.", flush=True)
                cues = {}
                def cue(index, rate):
                    if index >= round(rate) and "go" not in cues:
                        cues["go"] = index
                        print(f"\aGO. {'hold naturally; no deliberate shape' if shape == 'idle' else 'draw ONE ' + shape}", flush=True)
                    if index >= round(4*rate) and "stop" not in cues:
                        cues["stop"] = index
                        print("\aWAIT. Stop and hold still.", flush=True)
                rec = capture_serial(args.port, 8, sample_callback=cue)
                if set(cues) != {"go", "stop"}:
                    raise ValueError("Missing gesture cue boundaries")
                go, stop = cues["go"], cues["stop"]
                rec.metadata.update(dataset="independent_test", test_only=True, shape=shape,
                                    session=args.session, repetition=trial+1,
                                    phases=[dict(label="before", start=0., end=go/rec.rate),
                                            dict(label="gesture", start=go/rec.rate, end=stop/rec.rate),
                                            dict(label="after", start=stop/rec.rate, end=len(rec.predictions)/rec.rate)],
                                    cue_sample_indices=dict(go=go+HISTORY, stop=stop+HISTORY),
                                    label_basis="guided host cues at decoded sample boundaries; not measured motion onset")
                path = folder / f"{shape}_{datetime.now():%Y%m%d_%H%M%S_%f}.npz"
                tmp = path.with_suffix(".tmp")
                try:
                    rec.save(tmp)
                    tmp.rename(path)
                finally:
                    tmp.unlink(missing_ok=True)
                print(f"Saved {path.name}", flush=True)
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Completed captures kept.")
        return 0
    except (OSError, ValueError) as exc:
        print(f"FPGA test recording error: {exc}", file=sys.stderr)
        return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="/dev/ttyUSB1")
    parser.add_argument("--test", action="store_true", help="Independent test set, never saved in Data/")
    parser.add_argument("--fpga", action="store_true", help="With --test, capture live integrated FPGA samples and predictions")
    parser.add_argument("--repetitions", type=int, help="Target per class (default: 100 test, 200 training)")
    parser.add_argument("--session", default=datetime.now().strftime("session_%Y%m%d_%H%M%S"))
    args = parser.parse_args()
    if args.repetitions is None:
        args.repetitions = 100 if args.test else 200
    if args.fpga and not args.test:
        parser.error("--fpga requires --test")
    if args.repetitions < 1:
        parser.error("Use positive repetitions.")
    if Path(args.session).name != args.session or args.session in ("", ".", ".."):
        parser.error("Session must be a folder name.")
    if args.fpga:
        return record_fpga_tests(args)
    import serial
    try:
        with open_serial(serial, args.port) as port:
            rate = measure_sample_rate(port)
            if not 740 <= rate <= 850:
                raise ValueError(f"Unexpected sample rate: {rate:.2f} Hz.")
            folder = TEST_DIR / "raw" if args.test else DATA_DIR
            keyboard = sys.stdin.fileno()
            settings = termios.tcgetattr(keyboard) if sys.stdin.isatty() else None
            try:
                if settings is not None:
                    tty.setcbreak(keyboard)
                print(f"Raw mode (SW1/SW0 = 00). {rate:.2f} Hz. {args.repetitions} accepted recordings per shape.")
                print(f"Output: {folder} | Session: {args.session}")
                for name in SHAPES.values():
                    print(f"{name}: {accepted_count(folder, name)}/{args.repetitions}")
                print("1 idle | 2 square | 3 triangle | 4 circle | 5 stroke | Esc cancel batch | q quit", flush=True)
                record_captures(port, keyboard, folder, rate, args.repetitions, session=args.session, test=args.test)
            finally:
                if settings is not None:
                    termios.tcsetattr(keyboard, termios.TCSADRAIN, settings)
    except KeyboardInterrupt:
        print("\nStopped.")
    except (OSError, ValueError, termios.error) as exc:
        print(f"Recording error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
