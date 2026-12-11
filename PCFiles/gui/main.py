#!/usr/bin/env python3
"""IMU Gesture Analyzer: FPGA capture and synchronized recording replay."""
import argparse
from functools import partial
import os
from pathlib import Path
import sys
import traceback

os.environ.setdefault("PYQTGRAPH_QT_LIB", "PySide6")
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets as Q
import pyqtgraph as pg

from stream import capture_serial
from recording import (CLASSES, MODES, NETWORKS, UNKNOWN, HISTORY,
                       ROOT, confirm_all, discover_recordings, load_recording, project)

COLORS = ("#8b9bad", "#a78bfa", "#2dd4bf", "#60a5fa", "#f0ac55")
MODE_COLORS = ("#a9b5c5", "#60a5fa", "#2dd4bf")
PANEL, TEXT, MUTED = "#192432", "#e7edf5", "#a1afc0"
MISSING = "#344252"

STYLE = """
QMainWindow, QDialog, QScrollArea, QWidget#mainContent { background: #111923; color: #e7edf5; }
QWidget { color: #e7edf5; font-size: 13px; }
QLabel[muted="true"] { color: #a1afc0; }
QFrame[section="true"] { background: #192432; border: 1px solid #2e3c4d; border-radius: 6px; }
QLabel[sectionTitle="true"] { font-weight: 600; font-size: 14px; }
QPushButton, QComboBox, QSpinBox { background: #253449; border: 1px solid #41536a;
    border-radius: 5px; padding: 6px 10px; min-height: 20px; }
QPushButton:hover, QComboBox:hover { background: #32465e; }
QPushButton:disabled, QComboBox:disabled { color: #758398; background: #1b2837; }
QPushButton[primary="true"] { background: #2764a7; border-color: #467fbd; }
QProgressBar { background: #29394b; border: 0; border-radius: 4px; min-height: 7px; }
QProgressBar::chunk { background: #60a5fa; border-radius: 4px; }
QListWidget, QTableWidget { background: #151f2c; border: 1px solid #2e3c4d;
    border-radius: 4px; alternate-background-color: #1b2837; }
QListWidget::item { padding: 4px; border-radius: 5px; }
QListWidget::item:selected { background: #2a496a; border: 1px solid #60a5fa; }
QTableCornerButton::section { background: #263547; border: 0; }
QHeaderView::section { background: #263547; color: #c5d2e0; padding: 5px; border: 0; }
QSplitter::handle { background: #2e3c4d; width: 3px; height: 3px; }
QCheckBox { spacing: 6px; }
QScrollBar:vertical, QScrollBar:horizontal { background: #192432; border: 0; }
QScrollBar::handle { background: #506177; border-radius: 4px; min-height: 18px; min-width: 18px; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; width: 0; }
QToolTip { color: #e7edf5; background: #253449; border: 1px solid #52647a; }
"""


def label(text="", muted=False):
    w = Q.QLabel(text)
    if muted:
        w.setProperty("muted", True)
    return w


def combo(items):
    w = Q.QComboBox()
    w.addItems(items)
    return w


def group(title, layout):
    # A title in the actual layout, rather than a painted QGroupBox title
    # crossing the border, keeps content clear at different DPI/font scales.
    w = Q.QFrame()
    w.setProperty("section", True)
    outer = Q.QVBoxLayout(w)
    outer.setContentsMargins(12, 9, 12, 10)
    outer.setSpacing(7)
    heading = label(title)
    heading.setProperty("sectionTitle", True)
    outer.addWidget(heading)
    layout.setContentsMargins(0, 0, 0, 0)
    outer.addLayout(layout, 1)
    return w


def prediction_display(raw, confirmed, use_confirmed):
    if raw == UNKNOWN:
        return "n/a", UNKNOWN, False
    if use_confirmed and confirmed == UNKNOWN:
        return CLASSES[raw].title() + " ·", raw, True
    value = confirmed if use_confirmed else raw
    return CLASSES[value].title(), value, False


def configure_plot(plot):
    plot.setBackground(PANEL)
    plot.getPlotItem().hideButtons()
    plot.setMenuEnabled(False)
    for name in ("left", "bottom"):
        axis = plot.getAxis(name)
        axis.setPen(pg.mkPen("#66778b"))
        axis.setTextPen(pg.mkPen(MUTED))


def trajectory_plot():
    plot = pg.PlotWidget()
    configure_plot(plot)
    plot.setAspectLocked(True)
    plot.setLabel("bottom", "PCA 1", units="cm")
    plot.setLabel("left", "PCA 2", units="cm")
    plot.showGrid(x=True, y=True, alpha=.2)
    plot.plot()
    for color in ("#4ade80", "#f87171"):
        plot.plot(pen=None, symbol="o", symbolSize=8, symbolBrush=color, symbolPen=None)
    return plot


class LoadWorker(QtCore.QObject):
    progress = QtCore.Signal(str, int)
    result = QtCore.Signal(object)
    failed = QtCore.Signal(str)
    finished = QtCore.Signal()

    def __init__(self, path):
        super().__init__()
        self.path = path

    @QtCore.Slot()
    def run(self):
        try:
            loader = self.path if callable(self.path) else partial(load_recording, self.path)
            self.result.emit(loader(progress=self.progress.emit))
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")
            traceback.print_exc()
        finally:
            self.finished.emit()


class ThresholdDialog(Q.QDialog):
    def __init__(self, thresholds, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Confirmation thresholds")
        layout = Q.QVBoxLayout(self)
        layout.addWidget(label("Consecutive predictions needed to confirm a new class."))
        layout.addWidget(label("Geometric CNN defaults: 10 idle/stroke, 27 geometric. Other defaults are provisional.", True))
        grid = Q.QGridLayout()
        self.spins = []
        for j, c in enumerate(CLASSES):
            grid.addWidget(label(c.title()), 0, j+1)
        for i, n in enumerate(NETWORKS):
            grid.addWidget(label(n), i+1, 0)
            row = []
            for j in range(len(CLASSES)):
                spin = Q.QSpinBox()
                spin.setRange(1, 1000)
                spin.setValue(int(thresholds[i,j]))
                grid.addWidget(spin, i+1, j+1)
                row.append(spin)
            self.spins.append(row)
        layout.addLayout(grid)
        buttons = Q.QDialogButtonBox(Q.QDialogButtonBox.StandardButton.Ok |
                                     Q.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def values(self):
        return np.array([[s.value() for s in row] for row in self.spins])


class MainWindow(Q.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("IMU Gesture Analyzer")
        self.resize(1340, 1000)
        self.setMinimumSize(820, 650)
        self.recording = None
        self.confirmed = None
        self.events = []
        self.current_window = None
        self.projections = {}
        self.thread = None

        root = Q.QWidget()
        root.setObjectName("mainContent")
        scroll = Q.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(Q.QFrame.Shape.NoFrame)
        scroll.setWidget(root)
        self.setCentralWidget(scroll)
        layout = Q.QVBoxLayout(root)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)

        controls = Q.QHBoxLayout()
        self.examples = Q.QComboBox()
        self.examples.setSizeAdjustPolicy(Q.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.examples.setMinimumContentsLength(19)
        for path in discover_recordings():
            name = path.parent.name if "calibration" in path.parts else path.stem
            self.examples.addItem(name, str(path))
        self.examples.setEditable(True)
        self.examples.setInsertPolicy(Q.QComboBox.InsertPolicy.NoInsert)
        self.examples.completer().setFilterMode(QtCore.Qt.MatchFlag.MatchContains)
        self.load_button = Q.QPushButton("Load")
        self.load_button.setProperty("primary", True)
        self.load_button.clicked.connect(self.load_selected)
        self.open_button = Q.QPushButton("Open…")
        self.open_button.clicked.connect(self.open_file)
        self.record_button = Q.QPushButton("Start Recording")
        self.record_button.clicked.connect(self.start_recording)
        self.save_button = Q.QPushButton("Save…")
        self.save_button.clicked.connect(self.save_file)
        self.save_button.setEnabled(False)
        controls.addWidget(label("Recording"))
        controls.addWidget(self.examples, 1)
        controls.addWidget(self.load_button)
        controls.addWidget(self.open_button)
        controls.addWidget(self.save_button)
        controls.addWidget(self.record_button)
        layout.addLayout(controls)

        self.status = label("Offline · Select recording", True)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.progress = Q.QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setMaximumHeight(7)
        layout.addWidget(self.progress)
        self.progress.hide()
        options = Q.QHBoxLayout()
        self.ref_net = combo(NETWORKS)
        self.ref_mode = combo(MODES)
        self.ref_mode.setCurrentIndex(1)
        self.ref_net.currentIndexChanged.connect(self.rebuild_events)
        self.ref_mode.currentIndexChanged.connect(self.rebuild_events)
        self.threshold_button = Q.QPushButton("Thresholds…")
        self.threshold_button.clicked.connect(self.edit_thresholds)
        self.threshold_button.setEnabled(False)
        self.all_streams = Q.QCheckBox("All streams")
        self.all_streams.toggled.connect(self.draw_timeline)
        options.addWidget(label("Reference"))
        options.addWidget(self.ref_net)
        options.addWidget(label("Filter"))
        options.addWidget(self.ref_mode)
        options.addWidget(self.threshold_button)
        options.addStretch()
        options.addWidget(self.all_streams)
        layout.addLayout(options)

        timeline_layout = Q.QVBoxLayout()
        timeline_layout.setContentsMargins(2, 1, 2, 1)
        self.timeline = pg.PlotWidget()
        configure_plot(self.timeline)
        self.timeline.setFixedHeight(96)
        self.timeline.setLabel("bottom", "Time", units="s")
        self.timeline.setMouseEnabled(x=True, y=False)
        self.timeline.scene().sigMouseClicked.connect(self.timeline_clicked)
        timeline_layout.addWidget(self.timeline)
        legend = Q.QHBoxLayout()
        for c, color in zip(CLASSES, COLORS):
            w = label("■ " + c.title())
            w.setStyleSheet(f"color: {color};")
            legend.addWidget(w)
        legend.addWidget(label("· / faded: Pending    n/a: No prediction", True))
        legend.addStretch()
        timeline_layout.addLayout(legend)
        layout.addWidget(group("Classification", timeline_layout))

        gallery_layout = Q.QVBoxLayout()
        self.gallery_info = label("", True)
        self.gallery_info.setWordWrap(True)
        self.gallery_info.hide()
        gallery_layout.addWidget(self.gallery_info)
        self.gallery = Q.QListWidget()
        self.gallery.setViewMode(Q.QListView.ViewMode.IconMode)
        self.gallery.setResizeMode(Q.QListView.ResizeMode.Adjust)
        self.gallery.setMovement(Q.QListView.Movement.Static)
        self.gallery.setIconSize(QtCore.QSize(105, 70))
        self.gallery_cell_height = 70 + 2*self.gallery.fontMetrics().lineSpacing() + 22
        self.gallery.setGridSize(QtCore.QSize(146, self.gallery_cell_height))
        self.gallery.setFlow(Q.QListView.Flow.LeftToRight)
        self.gallery.setWrapping(False)
        self.gallery.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.gallery.setHorizontalScrollMode(Q.QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.gallery.setFixedHeight(self.gallery_cell_height + self.gallery.horizontalScrollBar().sizeHint().height() + 6)
        self.gallery.setSpacing(1)
        self.gallery.setWordWrap(True)
        self.gallery.setTextElideMode(QtCore.Qt.TextElideMode.ElideNone)
        self.gallery.currentRowChanged.connect(self.show_event)
        gallery_layout.addWidget(self.gallery)
        gallery_group = group("Confirmed gestures", gallery_layout)
        layout.addWidget(gallery_group)

        detail_layout = Q.QVBoxLayout()
        detail_header = Q.QHBoxLayout()
        self.detail_title = label("Window")
        self.detail_title.setStyleSheet("font-size: 17px; font-weight: 600;")
        self.detail_title.setWordWrap(True)
        detail_header.addWidget(self.detail_title, 1)
        self.mode_view = combo(("All filters", *MODES))
        self.mode_view.currentIndexChanged.connect(self.show_filters)
        self.prediction_view = combo(("Confirmed", "Instantaneous"))
        self.prediction_view.currentIndexChanged.connect(self.refresh_detail)
        detail_header.addWidget(self.mode_view)
        detail_header.addWidget(self.prediction_view)
        self.enlarge_button = Q.QPushButton("Enlarge…")
        self.enlarge_button.setEnabled(False)
        self.enlarge_button.clicked.connect(self.enlarge)
        detail_header.addWidget(self.enlarge_button)
        detail_layout.addLayout(detail_header)
        self.window_info = label("", True)
        self.window_info.setWordWrap(True)
        detail_layout.addWidget(self.window_info)

        plot_row = Q.QHBoxLayout()
        self.plots = []
        for mode in MODES:
            plot = trajectory_plot()
            plot.setFixedHeight(212)
            plot.setMouseEnabled(x=False, y=False)
            self.plots.append(plot)
            plot_row.addWidget(plot, 1)
        detail_layout.addLayout(plot_row, 1)
        for plot in self.plots:
            plot.setToolTip("Estimated displacement · shared PCA basis and scale · green start / red end")

        self.table = Q.QTableWidget(3, 3)
        self.table.setHorizontalHeaderLabels(MODES)
        self.table.setVerticalHeaderLabels(NETWORKS)
        self.table.horizontalHeader().setSectionResizeMode(Q.QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setSectionResizeMode(Q.QHeaderView.ResizeMode.Fixed)
        self.table.verticalHeader().setDefaultSectionSize(max(30, self.table.fontMetrics().height() + 12))
        self.table.setSizeAdjustPolicy(Q.QAbstractScrollArea.SizeAdjustPolicy.AdjustToContents)
        self.table.setSizePolicy(Q.QSizePolicy.Policy.Expanding, Q.QSizePolicy.Policy.Fixed)
        self.table.setFixedHeight(self.table.horizontalHeader().sizeHint().height() + self.table.verticalHeader().length() + 2*self.table.frameWidth() + 4)
        self.table.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.table.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.table.setEditTriggers(Q.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(Q.QAbstractItemView.SelectionMode.NoSelection)
        self.table.setAlternatingRowColors(True)
        detail_layout.addWidget(self.table)
        layout.addWidget(group("Trajectory & predictions", detail_layout))
        layout.addStretch(1)

    def load_selected(self):
        index = self.examples.findText(self.examples.currentText())
        if index < 0:
            self.status.setText("Select a matching recording from the drop-down list.")
            return
        self.load_path(self.examples.itemData(index))

    def open_file(self):
        path, _ = Q.QFileDialog.getOpenFileName(self, "Open recording", str(ROOT / "Data"),
                                               "Recordings (*.csv *.npz)")
        if path:
            self.load_path(path)

    def start_recording(self):
        if self.thread is not None:
            return
        dialog = Q.QDialog(self)
        dialog.setWindowTitle("FPGA recording")
        form = Q.QFormLayout(dialog)
        port = Q.QLineEdit("/dev/ttyUSB1")
        duration = Q.QSpinBox()
        duration.setRange(1,120)
        duration.setValue(10)
        duration.setSuffix(" s")
        form.addRow("Serial port",port)
        form.addRow("Duration",duration)
        form.addRow(label("Keep still during the initial 146-sample prehistory.", True))
        buttons = Q.QDialogButtonBox(Q.QDialogButtonBox.StandardButton.Ok |
                                     Q.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec():
            self.load_path(partial(capture_serial,port.text().strip(),duration.value()))

    def load_path(self, path):
        if self.thread is not None or not path:
            return
        self.load_button.setEnabled(False)
        self.record_button.setEnabled(False)
        self.open_button.setEnabled(False)
        self.save_button.setEnabled(False)
        self.examples.setEnabled(False)
        self.status.setText("Connecting to FPGA" if callable(path) else "Loading " + Path(path).name)
        self.progress.setValue(0)
        self.progress.show()
        self.thread = QtCore.QThread(self)
        self.worker = LoadWorker(path)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self.update_progress)
        self.worker.result.connect(self.set_recording)
        self.worker.failed.connect(self.load_failed)
        self.worker.finished.connect(self.thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.worker_finished)
        self.thread.start()

    @QtCore.Slot(str, int)
    def update_progress(self, text, value):
        self.status.setText(text)
        self.progress.setValue(value)

    @QtCore.Slot(str)
    def load_failed(self, error):
        self.status.setText("Loading failed: " + error)
        self.progress.hide()
        Q.QMessageBox.warning(self, "Recording could not be loaded", error)

    @QtCore.Slot()
    def worker_finished(self):
        self.thread.deleteLater()
        self.thread = None
        self.load_button.setEnabled(True)
        self.record_button.setEnabled(True)
        self.open_button.setEnabled(True)
        self.examples.setEnabled(True)
        self.save_button.setEnabled(self.recording is not None)

    @QtCore.Slot(object)
    def set_recording(self, recording):
        self.recording = recording
        self.current_window = None
        self.thresholds = recording.thresholds.copy()
        self.threshold_button.setEnabled(True)
        self.save_button.setEnabled(True)
        self.progress.hide()
        self.projections.clear()
        source = Path(recording.metadata.get("source", "recording")).name
        flags = []
        if not recording.metadata.get("sequence_verified"):
            flags.append("unverified source sequence")
        if recording.metadata.get("deadline_missed"):
            flags.append("FPGA deadline missed")
        if recording.metadata.get("synthetic_context"):
            flags.append("synthetic context in original file")
        source_kind = recording.metadata.get("source_kind", "Saved replay")
        valid = recording.predictions >= 0
        complete = int(np.count_nonzero(np.all(valid, axis=0)))
        self.status.setText(f"{source}  ·  {recording.times[-1]+1/recording.rate:.2f} s  ·  "
                            f"{recording.rate:.2f} Hz  ·  {len(recording.predictions)} windows  ·  {complete}/9 streams"
                            + ("  ·  " + ", ".join(flags) if flags else ""))
        self.status.setToolTip(f"{source}\n{source_kind}\nSource starts at {recording.metadata.get('source_start_s', 0):.2f} s\n"
                               + "\n".join(f"{net}: " + (recording.metadata.get("models", {}).get(net, {}).get("execution", "stored predictions")
                                   if np.any(valid[:,n,:]) else "model not run") for n, net in enumerate(NETWORKS)))
        for n in range(3):
            item = self.ref_net.model().item(n)
            enabled = bool(np.any(valid[:,n,:]))
            item.setEnabled(enabled)
            item.setToolTip("" if enabled else "No model predictions in this recording")
        if not np.any(valid[:,self.ref_net.currentIndex(),:]) and np.any(valid):
            self.ref_net.blockSignals(True)
            self.ref_net.setCurrentIndex(int(np.flatnonzero(np.any(valid, axis=(0,2)))[0]))
            self.ref_net.blockSignals(False)
        modes = np.flatnonzero(np.any(valid[:,self.ref_net.currentIndex(),:], axis=0))
        if len(modes) and self.ref_mode.currentIndex() not in modes:       # open on a filter that has predictions
            self.ref_mode.blockSignals(True)
            self.ref_mode.setCurrentIndex(int(modes[0]))
            self.ref_mode.blockSignals(False)
        self.recompute()

    def save_file(self):
        if self.recording is None:
            return
        path, _ = Q.QFileDialog.getSaveFileName(self, "Save offline replay", "gesture_recording.npz",
                                                "Replay archive (*.npz)")
        if path:
            try:
                self.recording.metadata["thresholds"] = self.thresholds.tolist()
                self.recording.save(path)
                self.status.setText("Saved " + path)
            except Exception as exc:
                Q.QMessageBox.warning(self, "Save failed", str(exc))

    def edit_thresholds(self):
        if self.recording is None:
            return
        dialog = ThresholdDialog(self.thresholds, self)
        if dialog.exec():
            self.thresholds = dialog.values()
            self.recording.metadata["thresholds"] = self.thresholds.tolist()
            self.recompute()

    def recompute(self, *_):
        if self.recording is None:
            return
        self.confirmed, self.confirmation_events = confirm_all(self.recording, self.thresholds)
        self.rebuild_events()

    def rebuild_events(self, *_):
        if self.recording is None:
            return
        ref = (self.ref_net.currentIndex(), self.ref_mode.currentIndex())
        self.events = self.confirmation_events[ref]
        self.gallery.blockSignals(True)
        self.gallery.clear()
        for i, (index, cls, confirmed_at) in enumerate(self.events):
            item = Q.QListWidgetItem(f"{i+1} · {CLASSES[cls].title()}\n{self.recording.times[index]:.2f} s")
            item.setSizeHint(QtCore.QSize(138, self.gallery_cell_height-4))
            item.setIcon(self.thumbnail(index, cls))
            item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignHCenter)
            item.setToolTip(f"Starts at window {index-HISTORY} to {index}; confirmed at window {confirmed_at}")
            self.gallery.addItem(item)
        self.gallery.blockSignals(False)
        self.gallery_info.setText("No confirmed gestures")
        self.gallery_info.setVisible(not self.events)
        self.draw_timeline()
        if self.current_window is not None:
            self.select_window(self.current_window)
        elif self.events:
            first_shape = next((i for i, e in enumerate(self.events) if e[1] in (1, 2, 3)), 0)
            self.gallery.setCurrentRow(first_shape)
        else:
            self.select_window(0)

    def get_projection(self, index):
        key = (index, self.ref_mode.currentIndex())
        if key not in self.projections:
            self.projections[key] = project(self.recording, *key)
        return self.projections[key]

    def thumbnail(self, index, cls):
        points = self.get_projection(index)[self.ref_mode.currentIndex()]
        pix = QtGui.QPixmap(105, 70)
        pix.fill(QtGui.QColor("#151f2c"))
        painter = QtGui.QPainter(pix)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        center = (points.max(0)+points.min(0))/2
        scale = 54/max(float(np.ptp(points, axis=0).max()), .5)
        xy = (points-center)*scale
        xy[:,0] += 52.5
        xy[:,1] = 35-xy[:,1]
        path = QtGui.QPolygonF([QtCore.QPointF(float(x), float(y)) for x,y in xy])
        painter.setPen(QtGui.QPen(QtGui.QColor(COLORS[cls]), 2))
        painter.drawPolyline(path)
        painter.setPen(QtGui.QPen(QtGui.QColor("#4ade80"), 4))
        painter.drawPoint(path[0])
        painter.setPen(QtGui.QPen(QtGui.QColor("#f87171"), 4))
        painter.drawPoint(path[-1])
        painter.end()
        return QtGui.QIcon(pix)

    def draw_timeline(self, *_):
        self.timeline.clear()
        if self.recording is None:
            return
        ref = (self.ref_net.currentIndex(), self.ref_mode.currentIndex())
        streams = [(n,m) for n in range(3) for m in range(3)] if self.all_streams.isChecked() else [ref]
        self.timeline.setFixedHeight(9*22+48 if len(streams)>1 else 96)
        times = self.recording.times
        dt = 1/self.recording.rate
        ticks = []
        for row, (n,m) in enumerate(streams):
            y = len(streams)-row-1
            ticks.append((y, f"{('Geo', 'Direct', 'SNN')[n]} / {MODES[m]}"))
            raw = self.recording.predictions[:,n,m]
            confirmed = self.confirmed[:,n,m]
            use_confirmed = self.prediction_view.currentIndex() == 0
            pending = (raw != UNKNOWN) & (confirmed == UNKNOWN) if use_confirmed else np.zeros(len(raw), dtype=bool)
            seq = np.where(confirmed == UNKNOWN, raw, confirmed) if use_confirmed else raw
            starts = np.r_[0, np.flatnonzero((seq[1:] != seq[:-1]) | (pending[1:] != pending[:-1]))+1]
            ends = np.r_[starts[1:], len(seq)]
            for a,b in zip(starts, ends):
                color = QtGui.QColor(MISSING if seq[a] == UNKNOWN else COLORS[seq[a]])
                if pending[a]:
                    color.setAlphaF(.45)
                bar = Q.QGraphicsRectItem(float(times[a]), y-.36, float((b-a)*dt), .72)
                bar.setPen(pg.mkPen(None))
                bar.setBrush(pg.mkBrush(color))
                self.timeline.addItem(bar)
        self.timeline.getAxis("left").setTicks([ticks])
        self.timeline.getAxis("left").setWidth(92)
        self.timeline.setYRange(-.55, len(streams)-.45, padding=0)
        self.timeline.setXRange(0, float(times[-1]+dt), padding=0)
        self.cursor = pg.InfiniteLine(pos=0, angle=90, pen=pg.mkPen("#ffffff", width=1.5))
        self.timeline.addItem(self.cursor)
        if self.current_window is not None:
            self.cursor.setPos(times[self.current_window])

    def timeline_clicked(self, event):
        if self.recording is None:
            return
        x = self.timeline.getPlotItem().vb.mapSceneToView(event.scenePos()).x()
        if 0 <= x <= self.recording.times[-1]+1/self.recording.rate:
            self.select_window(int(np.clip(np.floor(x*self.recording.rate), 0, len(self.recording.times)-1)))      # a window spans [t, t+1/rate)

    def show_filters(self, *_):
        selected = self.mode_view.currentIndex()
        for i, plot in enumerate(self.plots):
            plot.setVisible(selected == 0 or i == selected-1)

    def refresh_detail(self, *_):
        self.draw_timeline()
        if self.current_window is not None:
            self.select_window(self.current_window)

    def show_event(self, row):
        if 0 <= row < len(self.events):
            self.select_window(self.events[row][0])

    def select_window(self, index):
        if self.recording is None:
            return
        self.current_window = index
        r = self.recording
        row = next((i for i,e in enumerate(self.events) if e[0] == index), -1)
        self.gallery.blockSignals(True)
        self.gallery.setCurrentRow(row)
        self.gallery.blockSignals(False)
        self.enlarge_button.setEnabled(True)
        t = r.times[index]
        n, m = self.ref_net.currentIndex(), self.ref_mode.currentIndex()
        name, _, _ = prediction_display(int(r.predictions[index,n,m]), int(self.confirmed[index,n,m]), self.prediction_view.currentIndex() == 0)
        self.detail_title.setText(f"{name}  ·  {t:.2f} s")
        self.window_info.setText(f"Window {index-HISTORY} to {index}")
        self.window_info.setToolTip(f"147 samples · {t-HISTORY/r.rate:.3f} to {t:.3f} s")
        if row >= 0:
            _, _, confirmed_at = self.events[row]
            self.window_info.setToolTip(self.window_info.toolTip()+f"\nConfirmed at {r.times[confirmed_at]:.3f} s, {confirmed_at-index} windows later; dated back to the start of the run")
        if hasattr(self, "cursor"):
            self.cursor.setPos(t)
        xy = self.get_projection(index)
        self.show_filters()
        for i, plot in enumerate(self.plots):
            self.draw_trajectory(plot, xy, i)
        use_confirmed = self.prediction_view.currentIndex() == 0
        for n in range(3):
            for m in range(3):
                raw = int(r.predictions[index,n,m])
                confirmed = int(self.confirmed[index,n,m])
                name, value, pending = prediction_display(raw, confirmed, use_confirmed)
                item = Q.QTableWidgetItem(name)
                item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                color = QtGui.QColor(MUTED if value == UNKNOWN else COLORS[value])
                item.setForeground(color)
                if pending:
                    font = item.font()
                    font.setItalic(True)
                    item.setFont(font)
                item.setToolTip("No model prediction for this window" if raw == UNKNOWN else
                                f"Instantaneous: {CLASSES[raw].title()}\nConfirmed: " +
                                ("Pending" if confirmed == UNKNOWN else CLASSES[confirmed].title()))
                if (n,m) == (self.ref_net.currentIndex(), self.ref_mode.currentIndex()):
                    item.setBackground(QtGui.QColor("#304c6c"))
                self.table.setItem(n,m,item)

    def draw_trajectory(self, plot, xy, i):
        lo, hi = xy.min((0,1)), xy.max((0,1))
        center = (lo+hi)/2
        span = max(float((hi-lo).max())*1.12, .5)
        plot.setTitle(MODES[i], color=TEXT, size="11pt")
        curve, start, end = plot.listDataItems()
        curve.setData(xy[i,:,0], xy[i,:,1], pen=pg.mkPen(MODE_COLORS[i], width=2))
        start.setData(xy[i,:1,0], xy[i,:1,1])
        end.setData(xy[i,-1:,0], xy[i,-1:,1])
        plot.setRange(xRange=(center[0]-span/2, center[0]+span/2),
                      yRange=(center[1]-span/2, center[1]+span/2), padding=0)

    def enlarge(self):
        if self.current_window is None:
            return
        index = self.current_window
        xy = self.get_projection(index)
        dialog = Q.QDialog(self)
        dialog.setWindowTitle(self.detail_title.text())
        layout = Q.QVBoxLayout(dialog)
        layout.addWidget(label(self.window_info.text(), True))
        mode = combo(MODES)
        mode.setCurrentIndex(self.mode_view.currentIndex()-1 if self.mode_view.currentIndex() else self.ref_mode.currentIndex())
        layout.addWidget(mode)
        plot = trajectory_plot()
        layout.addWidget(plot, 1)
        def redraw(i):
            self.draw_trajectory(plot, xy, i)
        mode.currentIndexChanged.connect(redraw)
        redraw(mode.currentIndex())
        dialog.resize(780, 720)
        dialog.exec()

    def closeEvent(self, event):
        if self.thread is not None:
            self.status.setText("Finish loading the recording before closing.")
            event.ignore()
        else:
            event.accept()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", nargs="?", type=Path)
    args = parser.parse_args()
    app = Q.QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    pg.setConfigOptions(antialias=True)
    window = MainWindow()
    window.show()
    if args.recording:
        QtCore.QTimer.singleShot(0, lambda: window.load_path(args.recording))
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())

