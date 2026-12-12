"""Run the offline pipeline regression on existing real recordings (no FPGA)."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path
import tempfile
import time
import numpy as np
from recording import (Recording, CLASSES, discover_recordings, load_recording,
                       confirm, confirm_all, project)


def stream_checks(collect=None):
    """Check batch-based timing, endpoint trimming and fault handling."""
    from stream import SAMPLE, RESULT, FAULT, collect_recording
    from recording import HISTORY
    collect = collect or collect_recording
    rate, count = 49.0, 98
    zero = np.zeros(18, dtype=np.int16)

    def batches(first_size, late_fault, early_fault=False, *, overshoot=0, second_size=1):
        end = HISTORY+count
        total, index = end+overshoot, 0
        while index < total:
            size = first_size if index == 0 else second_size if index == first_size else 1
            last = min(total, index+size)
            frames = []
            for j in range(index, last):
                frames.append((SAMPLE, 1000+j, (0, zero+j)))
                if j >= HISTORY:
                    frames.append((RESULT, 1000+j, ([1]*9, 6 if j >= end else 0)))
                if late_fault and j == end:
                    frames.append((FAULT, 1000+end, 0xE))
            if early_fault and index == 60:
                frames.append((FAULT, 1000+index, 0xE))
            if late_fault and last == end == total:
                frames.append((FAULT, 1000+end, 0xE))
            yield last/rate, frames
            index = last

    for first_size in (1, 30):
        r = collect(batches(first_size, late_fault=True), count/rate, "synthetic")
        assert abs(r.rate-rate) < .5 and len(r.predictions) == count, (first_size, r.rate)
    for first_size in (30, HISTORY+count+1):
        oversized = batches(first_size, late_fault=True, second_size=300, overshoot=80)
        r = collect(oversized, count/rate, "synthetic")
        np.testing.assert_array_equal(r.samples[:, 0, 0], np.arange(HISTORY+count))
        assert r.predictions.shape == (count, 3, 3) and np.all(r.predictions == 1)
        assert not r.metadata["deadline_missed"]
    try:
        collect(batches(1, late_fault=False, early_fault=True), count/rate, "synthetic")
        raise AssertionError("a fault inside the capture must be rejected")
    except ValueError as error:
        assert "fault" in str(error)


def main():
    stream_checks()
    examples = [p for p in discover_recordings() if "calibration" in p.parts]
    assert len(examples) >= 12, "Continuous calibration recordings are missing"
    start = time.monotonic()
    predictions = detections = 0
    first = None
    for path in examples:
        r = load_recording(path)
        first = first or r
        assert np.all(r.predictions[:,0,:] >= 0)
        assert np.all(r.predictions[:,1:,:] == -1)
        assert r.window(0).shape == r.window_q12(0).shape == (3,147,6)
        _, events = confirm_all(r, r.thresholds)
        expected = CLASSES.index(path.parent.name.split("_")[1])
        for mode in range(3):
            sequence = [p for _,p,_ in events[0,mode]]
            geometric = [p for p in sequence if p in (1,2,3)]
            assert geometric == ([expected]*3 if expected in (1,2,3) else []), (path,mode,sequence)
            if geometric:
                indices = [i for i,p in enumerate(sequence) if p in (1,2,3)]
                for a,b in zip(indices, indices[1:]):
                    assert 0 in sequence[a+1:b], (path,mode,sequence)  # the hand rests between two shapes
            detections += len(geometric)
        predictions += r.predictions[:,0,:].size
    print(f"{len(examples)} calibration recordings: {predictions} predictions, {detections} geometric confirmations")

    # A zero confirmation threshold is refused when the recording is validated, not when the GUI shows it.
    try:
        Recording(first.samples, first.timestamps, first.predictions, {**first.metadata, "thresholds": [[0]*5]*3}).validate()
        raise AssertionError("a zero threshold must be rejected")
    except ValueError:
        pass

    # Missing samples must break a candidate run; repeated classes after a
    # different confirmed class must create another event.
    seq = [3]*2+[-1]+[3]*3+[0]*3+[3]*3
    confirmed, events = confirm(seq, [3]*5)
    assert events == [(3,3,5),(6,0,8),(9,3,11)]       # dated back to the start of each run
    assert np.all(confirmed[:3] == -1) and np.all(confirmed[3:6] == 3) and np.all(confirmed[6:9] == 0)

    with tempfile.TemporaryDirectory() as d:
        path = Path(d)/"replay.npz"
        first.save(path)
        restored = Recording.load(path)
        assert np.array_equal(first.samples, restored.samples)
        assert np.array_equal(first.predictions, restored.predictions)
        assert np.array_equal(first.timestamps, restored.timestamps)
        assert confirm_all(first, first.thresholds)[1] == confirm_all(restored, restored.thresholds)[1]
        assert np.array_equal(project(first, 0, 1), project(restored, 0, 1))
        restored.predictions[0,0,0] = -1
        restored.save(path)
        repaired = load_recording(path)
        assert np.array_equal(first.predictions, repaired.predictions)

    from main import MainWindow, STYLE, Q
    app = Q.QApplication([])
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    window = MainWindow()
    window.show()
    window.load_path(examples[0])
    deadline = time.monotonic()+15
    while window.thread is not None and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.01)
    assert window.thread is None and window.recording is not None
    confirmed, events = confirm_all(window.recording, window.thresholds)
    for mode in range(3):
        window.ref_mode.setCurrentIndex(mode)
        assert window.events == events[0, mode]
        for index, cls, confirmed_at in window.events:
            assert confirmed_at - index + 1 == window.thresholds[0, cls]
            assert np.all(confirmed[index:confirmed_at+1, 0, mode] == cls)
    assert not window.ref_net.model().item(1).isEnabled()
    assert not window.ref_net.model().item(2).isEnabled()
    window.ref_mode.setCurrentIndex(1)
    assert window.table.item(1,0).text() == "n/a"
    # A confirmed class is dated back to the start of its run; a prediction outside any confirmed run stays visible
    # as pending (" ·").
    window.select_window(0)
    assert window.current_window == 0
    for mode in range(3):
        value, confirmed_value = window.recording.predictions[0,0,mode], window.confirmed[0,0,mode]
        expected = CLASSES[confirmed_value].title() if confirmed_value != -1 else CLASSES[value].title()+" ·"
        assert window.table.item(0,mode).text() == expected
    window.prediction_view.setCurrentIndex(1)
    for mode in range(3):
        assert window.table.item(0,mode).text() == CLASSES[window.recording.predictions[0,0,mode]].title()
    window.prediction_view.setCurrentIndex(0)
    # No confirmed events does not imply no inference output.
    window.thresholds[0] = 10000
    window.recompute()
    assert not window.events and window.current_window == 0
    assert window.table.item(0,0).text().endswith(" ·")
    window.thresholds = window.recording.thresholds.copy()
    window.recompute()
    window.select_window(len(window.recording.times)-1)
    assert window.table.item(0,0).text() != "n/a"
    window.all_streams.setChecked(True)
    window.prediction_view.setCurrentIndex(1)
    window.mode_view.setCurrentIndex(2)
    app.processEvents()
    assert sum(p.isVisible() for p in window.plots) == 1
    # Resizing or showing the expanded timeline must not hide gallery
    # captions or the bottom comparison row behind fixed-height boxes.
    for width, height in ((1340, 1000), (1000, 800), (820, 650), (1920, 1080)):
        window.resize(width, height)
        for expanded in (False, True):
            window.all_streams.setChecked(expanded)
            app.processEvents()
            assert window.centralWidget().horizontalScrollBar().maximum() == 0
            assert window.gallery.viewport().height() >= window.gallery_cell_height
            assert window.table.viewport().height() >= window.table.verticalHeader().length()
    # Predictions in the Raw mode only: the window opens on Raw, not on the empty FIR.
    raw_only = Recording(first.samples, first.timestamps, first.predictions.copy(), dict(first.metadata))
    raw_only.predictions[:,:,1:] = -1
    window.set_recording(raw_only)
    assert window.ref_mode.currentIndex() == 0 and window.events
    window.close()
    print(f"Confirmation, archive roundtrip, GUI worker and controls passed ({time.monotonic()-start:.2f} s)")


if __name__ == "__main__":
    main()

