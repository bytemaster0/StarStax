"""StarStax graphical interface (PySide6)."""
from __future__ import annotations

import os
import sys
import threading
import time
import traceback

import numpy as np
from PySide6.QtCore import QSettings, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QImage, QKeySequence, QPainter, QPalette, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDockWidget, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGraphicsPixmapItem, QGraphicsScene, QGraphicsView, QGroupBox, QHBoxLayout, QHeaderView,
    QLabel, QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea,
    QSlider, QSpinBox, QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout, QWidget,
)

from . import __version__
from . import combine as cb
from .processing import VIEWS, Params, Processor, save_image, to_uint8
from .stacker import Cancelled, StackConfig, Stacker, load_stack, save_stack

APP = "StarStax"

# (attribute, label, min, max, decimals, tooltip)
LEVERS = [
    ("Tone", [
        ("stretch", "Stretch", 0.0, 1.0, 2,
         "How strongly faint nebulosity / galaxy arms are brought up."),
        ("highlights", "Highlight protection", 0.0, 1.0, 2,
         "Compresses bright cores (galaxy nuclei, nebula cores) so they don't burn out."),
        ("black", "Sky darkness", 0.0, 1.0, 2,
         "Darkens the background sky. Too high clips faint detail."),
    ]),
    ("Colour", [
        ("saturation", "Saturation", 0.0, 3.0, 2, "Colour intensity of the nebula / galaxy."),
        ("temperature", "Temperature", -1.0, 1.0, 2, "Cooler (blue) ... warmer (yellow/red)."),
        ("tint", "Tint", -1.0, 1.0, 2, "Green ... magenta."),
        ("scnr", "Green removal", 0.0, 1.0, 2,
         "Removes the green cast typical of one-shot-colour cameras."),
    ]),
    ("Detail", [
        ("denoise", "Noise reduction", 0.0, 1.0, 2,
         "Smooths noise; applied before stretching so detail is kept."),
        ("detail", "Local contrast", 0.0, 1.5, 2,
         "Brings out structure: dust lanes, spiral arms, nebula filaments."),
        ("sharpen", "Sharpening", 0.0, 1.0, 2, "Fine detail sharpening (stars are not affected)."),
    ]),
    ("Stars", [
        ("star_intensity", "Star brightness", 0.0, 1.5, 2,
         "Brightness of the star layer. Lower = nebula/galaxy dominates."),
        ("star_reduction", "Star size reduction", 0.0, 1.0, 2,
         "Shrinks star halos so they don't overpower the target."),
        ("star_saturation", "Star colour", 0.0, 3.0, 2, "Colour saturation of the stars."),
        ("halo_fix", "Blue halo fix", 0.0, 1.0, 2,
         "Removes the blue/violet fringe around bright stars typical of small refractors."),
        ("star_mask", "Star mask size", 0.5, 2.0, 2,
         "Grow the star mask if halos remain in the starless view; shrink if it eats detail."),
    ]),
    ("Background", [
        ("gradient", "Gradient removal", 0.0, 1.0, 2,
         "Removes light-pollution / moon gradients. Lower it for nebulae that fill the frame."),
        ("gradient_degree", "Gradient complexity", 1, 4, 0,
         "1 = simple linear gradient, 4 = complex shapes."),
    ]),
]
HEAVY = {"gradient", "gradient_degree", "star_mask", "crop"}


# ---------------------------------------------------------------------------
# widgets
# ---------------------------------------------------------------------------

class ImageView(QGraphicsView):
    zoomChanged = Signal(float)

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.item = QGraphicsPixmapItem()
        self.item.setTransformationMode(Qt.SmoothTransformation)
        self.scene().addItem(self.item)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setBackgroundBrush(QColor(12, 12, 14))
        self.setFrameShape(QGraphicsView.NoFrame)
        self._full_size = None
        self._fit = True

    def set_image(self, rgb: np.ndarray, scale: float = 1.0):
        h, w = rgb.shape[:2]
        rgb = np.ascontiguousarray(rgb)
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        self.item.setPixmap(QPixmap.fromImage(qimg))
        self.item.setScale(1.0 / scale)
        full = (round(w / scale), round(h / scale))
        self.scene().setSceneRect(0, 0, *full)
        if self._full_size != full:
            self._full_size = full
            self._fit = True
        if self._fit:
            self.fit()

    def fit(self):
        self._fit = True
        self.fitInView(self.scene().sceneRect(), Qt.KeepAspectRatio)
        self.zoomChanged.emit(self.transform().m11())

    def actual(self):
        self._fit = False
        self.resetTransform()
        self.zoomChanged.emit(1.0)

    def wheelEvent(self, ev):
        f = 1.25 if ev.angleDelta().y() > 0 else 0.8
        z = self.transform().m11() * f
        if 0.05 < z < 16:
            self._fit = False
            self.scale(f, f)
            self.zoomChanged.emit(z)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        if self._fit:
            self.fit()


class Lever(QWidget):
    changed = Signal(str, float)

    def __init__(self, attr, label, lo, hi, dec, tip):
        super().__init__()
        self.attr, self.lo, self.hi, self.dec = attr, lo, hi, dec
        self.steps = int(hi - lo) if dec == 0 else 200
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 2, 0, 2)
        lay.setSpacing(0)
        top = QHBoxLayout()
        self.name = QLabel(label)
        self.val = QLabel()
        self.val.setAlignment(Qt.AlignRight)
        self.val.setMinimumWidth(40)
        top.addWidget(self.name)
        top.addWidget(self.val)
        lay.addLayout(top)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, self.steps)
        self.slider.valueChanged.connect(self._moved)
        lay.addWidget(self.slider)
        self.setToolTip(tip)
        self.default = lo

    def value(self) -> float:
        v = self.lo + (self.hi - self.lo) * self.slider.value() / self.steps
        return round(v) if self.dec == 0 else round(v, self.dec)

    def set_value(self, v: float, emit=False):
        self.slider.blockSignals(not emit)
        self.slider.setValue(int(round((v - self.lo) / (self.hi - self.lo) * self.steps)))
        self.slider.blockSignals(False)
        self._label()

    def _label(self):
        v = self.value()
        self.val.setText(f"{int(v)}" if self.dec == 0 else f"{v:.2f}")

    def _moved(self, _):
        self._label()
        self.changed.emit(self.attr, float(self.value()))

    def mouseDoubleClickEvent(self, ev):  # double-click resets this lever
        self.set_value(self.default, emit=True)


# ---------------------------------------------------------------------------
# workers
# ---------------------------------------------------------------------------

class StackThread(QThread):
    progress = Signal(str, int, int)
    log = Signal(str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, stacker: Stacker, cfg: StackConfig):
        super().__init__()
        self.stacker, self.cfg = stacker, cfg
        self.cancel = threading.Event()

    def run(self):
        self.stacker.log = self.log.emit
        last = [0.0]

        def prog(label, done, total):
            now = time.time()
            if done == total or now - last[0] > 0.1:
                last[0] = now
                self.progress.emit(label, done, total)
        try:
            res = self.stacker.stack(self.cfg, prog, self.cancel)
            self.done.emit(res)
        except Cancelled:
            self.failed.emit("Cancelled.")
        except Exception as e:  # noqa: BLE001
            self.failed.emit(f"{e}\n\n{traceback.format_exc()}")


class RenderThread(QThread):
    rendered = Signal(int, object, float)
    status = Signal(str)
    failed = Signal(str)

    def __init__(self):
        super().__init__()
        self._cond = threading.Condition()
        self._req = None
        self._proc: Processor | None = None
        self._stop = False

    def set_processor(self, proc):
        with self._cond:
            self._proc = proc
            self._req = None

    def request(self, params: Params, view: str, token: int):
        with self._cond:
            self._req = (params.copy(), view, token)
            self._cond.notify()

    def stop(self):
        with self._cond:
            self._stop = True
            self._cond.notify()

    def run(self):
        while True:
            with self._cond:
                while self._req is None and not self._stop:
                    self._cond.wait()
                if self._stop:
                    return
                (p, view, token), self._req = self._req, None
                proc = self._proc
            if proc is None:
                continue
            try:
                if proc.needs_heavy(p):
                    self.status.emit("Modelling background and separating stars…")
                for sc in proc.preview_scales():
                    t0 = time.time()
                    img = proc.render(p, view, sc)
                    self.rendered.emit(token, to_uint8(img), sc)
                    self.status.emit(f"Rendered {'preview' if sc < 1 else 'full resolution'} "
                                     f"in {time.time() - t0:.1f}s")
                    with self._cond:
                        if self._req is not None or self._stop:
                            break
            except Exception:  # noqa: BLE001
                self.failed.emit(traceback.format_exc())


class ExportThread(QThread):
    done = Signal(str)
    failed = Signal(str)

    def __init__(self, proc: Processor, params: Params, paths: list[str]):
        super().__init__()
        self.proc, self.params, self.paths = proc, params.copy(), paths

    def run(self):
        try:
            img = self.proc.render(self.params, "Final", 1.0)
            for p in self.paths:
                save_image(p, img)
            self.done.emit("\n".join(self.paths))
        except Exception:  # noqa: BLE001
            self.failed.emit(traceback.format_exc())


class CombineThread(QThread):
    progress = Signal(str, int, int)
    log = Signal(str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, img, cov, meta, sources, sessions, threads):
        super().__init__()
        self.args = (img, cov, meta, sources, sessions, threads)
        self.cancel = threading.Event()

    def run(self):
        img, cov, meta, sources, sessions, threads = self.args
        try:
            res = cb.combine(img, cov, meta, sources, sessions, threads,
                             progress=lambda l, d, t: self.progress.emit(l, d, t),
                             cancel=self.cancel, log=self.log.emit)
            self.done.emit(res)
        except Cancelled:
            self.failed.emit("Cancelled.")
        except Exception as e:  # noqa: BLE001
            self.failed.emit(str(e) if isinstance(e, RuntimeError) else traceback.format_exc())


class CombineDialog(QDialog):
    """Pick finished stacks (e.g. the Seestar's Stacked_*.fit) to add to the current one."""

    COLS = ("Stack", "Frames", "Integration", "Last frame (UTC)", "Note")

    def __init__(self, parent, sources, meta, sessions, start_dir, raw_folders=()):
        """``sessions``: the nights recorded in the stack, or None for an older stack;
        then they are inferred from ``raw_folders`` and the stacks' ``_sub`` folders."""
        super().__init__(parent)
        self.setWindowTitle("Combine with other stacks")
        self.resize(980, 520)
        self.sources, self.meta, self.sessions, self.start_dir = sources, meta, sessions, start_dir
        self.recorded = sessions is not None
        self.raw_folders = [f for f in raw_folders if f]
        lay = QVBoxLayout(self)
        intro = QLabel(
            "Adds the light from finished stacks, typically the Seestar's own "
            "<i>Stacked_*.fit</i> files from nights whose raw frames were not saved. "
            "They are aligned, matched in brightness and colour, and weighted by their "
            "measured noise.")
        intro.setWordWrap(True)
        lay.addWidget(intro)
        warn = QLabel("<b>Note:</b> " + cb.CAVEAT)
        warn.setWordWrap(True)
        warn.setStyleSheet("color:#f0c060;")
        lay.addWidget(warn)
        self.w_sess = QLabel()
        self.w_sess.setWordWrap(True)
        self.w_sess.setVisible(not self.recorded)
        lay.addWidget(self.w_sess)
        self.table = QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeToContents)
        hh.setStretchLastSection(True)
        lay.addWidget(self.table)
        row = QHBoxLayout()
        b_add = QPushButton("Add files…")
        b_add.clicked.connect(self.add_files)
        row.addWidget(b_add)
        b_auto = QPushButton("Auto-select")
        b_auto.setToolTip("Tick the stacks that add new nights; untick duplicates.")
        b_auto.clicked.connect(self.auto)
        row.addWidget(b_auto)
        row.addStretch(1)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Combine")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        row.addWidget(bb)
        lay.addLayout(row)
        self.auto()

    def fill(self):
        self.table.setRowCount(len(self.sources))
        for r, s in enumerate(self.sources):
            it = QTableWidgetItem(s.name)
            it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if s.use else Qt.Unchecked)
            it.setToolTip(s.path)
            self.table.setItem(r, 0, it)
            end = max((b for _, b in s.sessions), default=None)
            vals = (str(s.frames or "?"), f"{s.exposure / 60:.0f} min" if s.exposure else "?",
                    f"{end:%Y-%m-%d %H:%M}" if end else "?", s.note)
            for c, v in enumerate(vals, 1):
                self.table.setItem(r, c, QTableWidgetItem(v))

    def _infer_sessions(self):
        """Older stack: assume it holds every night of the matching raw folders."""
        if self.recorded:
            return
        self.sessions, used = cb.infer_raw_sessions(self.sources, self.raw_folders)
        if used:
            names = ", ".join("<i>%s</i>" % os.path.basename(os.path.normpath(f)) for f in used)
            self.w_sess.setText(
                "This stack doesn't record which nights it covers (it was made with an "
                f"older StarStax), so every night with raw frames in {names} is treated as "
                "already included. That may skip a stack that would have added light, but "
                "never counts light twice.")
            self.w_sess.setStyleSheet("color:#aaa;")
        else:
            self.w_sess.setText(
                "<b>This stack does not record which nights it covers</b> (it was made with "
                "an older StarStax) and no raw-frame folder was found for these stacks. "
                "Don't tick stacks from the same nights as your raw frames, or that light "
                "is counted twice.")
            self.w_sess.setStyleSheet("color:#ff8060;")

    def auto(self):
        self._infer_sessions()
        cb.plan(self.meta, self.sessions, self.sources)
        self.fill()

    def add_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Add stacks", self.start_dir, "FITS stacks (*.fit *.fits *.fts);;All files (*)")
        known = {s.path for s in self.sources}
        for p in paths:
            if p not in known:
                try:
                    self.sources.append(cb.describe(p))
                except Exception as e:  # noqa: BLE001
                    QMessageBox.warning(self, "Cannot read", f"{p}\n{e}")
        if paths:
            self.start_dir = os.path.dirname(paths[0])
            self.auto()

    def chosen(self):
        for r, s in enumerate(self.sources):
            s.use = self.table.item(r, 0).checkState() == Qt.Checked
        return [s for s in self.sources if s.use]


# ---------------------------------------------------------------------------
# main window
# ---------------------------------------------------------------------------

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{APP} {__version__} - Seestar stacking & processing")
        self.settings = QSettings(APP, APP)
        self.stacker: Stacker | None = None
        self.proc: Processor | None = None
        self.params = Params()
        self.result = None
        self.stack_path = ""      # file the current stack was opened from
        self.stack_thread: StackThread | None = None
        self.export_thread: ExportThread | None = None
        self.combine_thread: CombineThread | None = None
        self.token = 0
        self.levers: dict[str, Lever] = {}

        self.render_thread = RenderThread()
        self.render_thread.rendered.connect(self._on_rendered)
        self.render_thread.status.connect(self.statusBar().showMessage)
        self.render_thread.failed.connect(lambda m: self._error("Processing failed", m))
        self.render_thread.start()

        self.debounce = QTimer(self, singleShot=True, interval=120)
        self.debounce.timeout.connect(self._request_render)

        self._build_ui()
        self._build_menu()
        self.resize(1500, 950)
        g = self.settings.value("geometry")
        if g is not None:
            self.restoreGeometry(g)
        self._set_levers(self.params)
        self._enable_processing(False)

    # -- UI construction ---------------------------------------------------
    def _build_ui(self):
        # centre: viewer
        centre = QWidget()
        cl = QVBoxLayout(centre)
        cl.setContentsMargins(0, 0, 0, 0)
        bar = QHBoxLayout()
        bar.setContentsMargins(6, 4, 6, 0)
        bar.addWidget(QLabel("View:"))
        self.view_combo = QComboBox()
        self.view_combo.addItems(VIEWS)
        self.view_combo.currentIndexChanged.connect(self._request_render)
        bar.addWidget(self.view_combo)
        bar.addStretch(1)
        self.zoom_label = QLabel("")
        bar.addWidget(self.zoom_label)
        b_fit = QToolButton(text="Fit")
        b_fit.clicked.connect(lambda: self.viewer.fit())
        b_one = QToolButton(text="100%")
        b_one.clicked.connect(lambda: self.viewer.actual())
        bar.addWidget(b_fit)
        bar.addWidget(b_one)
        cl.addLayout(bar)
        self.viewer = ImageView()
        self.viewer.zoomChanged.connect(lambda z: self.zoom_label.setText(f"{z * 100:.0f}%"))
        cl.addWidget(self.viewer, 1)
        self.placeholder = QLabel("Open a Seestar raw folder (File ▸ Open raw folder) to begin,\n"
                                  "or open an existing stacked image.")
        self.placeholder.setAlignment(Qt.AlignCenter)
        self.placeholder.setStyleSheet("color:#888; font-size:15px;")
        cl.addWidget(self.placeholder)
        self.viewer.hide()
        self.setCentralWidget(centre)

        # left: stacking
        left = QWidget()
        ll = QVBoxLayout(left)
        src = QGroupBox("1 · Source")
        sl = QVBoxLayout(src)
        b_open = QPushButton("Open raw folder…")
        b_open.clicked.connect(self.open_folder)
        sl.addWidget(b_open)
        b_stk = QPushButton("Open stacked image…")
        b_stk.clicked.connect(self.open_stack)
        sl.addWidget(b_stk)
        self.b_combine = QPushButton("Combine with Seestar stacks…")
        self.b_combine.setToolTip(
            "Add the light from the Seestar's own stacks (Stacked_*.fit) for nights whose raw "
            "frames weren't saved.\n" + cb.CAVEAT)
        self.b_combine.clicked.connect(self.combine_stacks)
        self.b_combine.setEnabled(False)
        sl.addWidget(self.b_combine)
        self.src_label = QLabel("No folder selected")
        self.src_label.setWordWrap(True)
        self.src_label.setStyleSheet("color:#aaa;")
        sl.addWidget(self.src_label)
        self.group_combo = QComboBox()
        self.group_combo.setToolTip("Frames are grouped by filter, exposure and size.")
        sl.addWidget(self.group_combo)
        ll.addWidget(src)

        stk = QGroupBox("2 · Stack")
        fl = QFormLayout(stk)
        self.cb_reject = QCheckBox("Auto-reject bad frames")
        self.cb_reject.setChecked(True)
        self.cb_reject.setToolTip("Drops frames with clouds, trailing or poor focus/seeing.")
        fl.addRow(self.cb_reject)
        self.cb_weight = QCheckBox("Weight frames by quality")
        self.cb_weight.setChecked(True)
        fl.addRow(self.cb_weight)
        self.cb_fpn = QCheckBox("Remove hot pixels / sensor pattern")
        self.cb_fpn.setChecked(True)
        self.cb_fpn.setToolTip("Builds a synthetic dark from your lights and corrects hot pixels.")
        fl.addRow(self.cb_fpn)
        self.sp_keep = QSpinBox()
        self.sp_keep.setRange(10, 100)
        self.sp_keep.setValue(100)
        self.sp_keep.setSuffix(" %")
        self.sp_keep.setToolTip("Keep only the best N% of the accepted frames.")
        fl.addRow("Keep best", self.sp_keep)
        self.sp_kappa = QDoubleSpinBox()
        self.sp_kappa.setRange(1.5, 6.0)
        self.sp_kappa.setSingleStep(0.1)
        self.sp_kappa.setValue(2.8)
        self.sp_kappa.setToolTip("Sigma-clipping strength: lower rejects satellites/planes more "
                                 "aggressively.")
        fl.addRow("Rejection κ", self.sp_kappa)
        self.cmb_drizzle = QComboBox()
        for label, val in (("Off", 0.0), ("1× (Bayer drizzle)", 1.0), ("1.5×", 1.5), ("2×", 2.0)):
            self.cmb_drizzle.addItem(label, val)
        self.cmb_drizzle.setToolTip(
            "Drizzle integration: places every raw sensor pixel on a finer output grid using the "
            "sub-pixel alignment of many frames.\n"
            "1×: no debayer interpolation, crisper colour.  1.5× / 2×: higher-resolution result "
            "(tighter, rounder stars, finer detail).\nNeeds lots of frames (100+); stacking takes "
            "about twice as long and the image is larger.")
        fl.addRow("Drizzle", self.cmb_drizzle)
        self.sp_pixfrac = QDoubleSpinBox()
        self.sp_pixfrac.setRange(0.3, 1.0)
        self.sp_pixfrac.setSingleStep(0.05)
        self.sp_pixfrac.setValue(float(self.settings.value("pixfrac", 0.75)))
        self.sp_pixfrac.setToolTip("Drizzle drop size (pixfrac). Smaller = sharper but noisier; "
                                   "raise it if you have few frames.")
        self.sp_pixfrac.setEnabled(False)
        self.cmb_drizzle.currentIndexChanged.connect(
            lambda _: self.sp_pixfrac.setEnabled(bool(self.cmb_drizzle.currentData())))
        i = self.cmb_drizzle.findData(float(self.settings.value("drizzle", 0.0)))
        self.cmb_drizzle.setCurrentIndex(max(i, 0))
        fl.addRow("Drop size", self.sp_pixfrac)
        self.sp_threads = QSpinBox()
        self.sp_threads.setRange(1, 128)
        self.sp_threads.setValue(int(self.settings.value("threads", os.cpu_count() or 4)))
        fl.addRow("Threads", self.sp_threads)
        row = QHBoxLayout()
        self.b_stack = QPushButton("Stack")
        self.b_stack.setStyleSheet("font-weight:bold; padding:6px;")
        self.b_stack.clicked.connect(self.start_stack)
        self.b_stack.setEnabled(False)
        self.b_cancel = QPushButton("Cancel")
        self.b_cancel.clicked.connect(self.cancel_stack)
        self.b_cancel.setEnabled(False)
        row.addWidget(self.b_stack, 2)
        row.addWidget(self.b_cancel, 1)
        fl.addRow(row)
        self.progress = QProgressBar()
        self.progress.setTextVisible(True)
        fl.addRow(self.progress)
        self.out_label = QLabel()
        self.out_label.setWordWrap(True)
        self.out_label.setStyleSheet("color:#aaa;")
        b_out = QPushButton("Output folder…")
        b_out.clicked.connect(self.choose_output)
        fl.addRow(b_out)
        fl.addRow(self.out_label)
        ll.addWidget(stk)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["Frame", "Stars", "FWHM", "Round", "Transp.",
                                              "Weight", "Status"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSortingEnabled(True)
        frames_box = QGroupBox("Frames")
        fb = QVBoxLayout(frames_box)
        fb.addWidget(self.table)
        ll.addWidget(frames_box, 1)
        dock_l = QDockWidget("Stacking", self)
        dock_l.setObjectName("stacking")
        dock_l.setWidget(left)
        dock_l.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        self.addDockWidget(Qt.LeftDockWidgetArea, dock_l)
        left.setMinimumWidth(330)

        # right: processing levers
        right = QWidget()
        rl = QVBoxLayout(right)
        top = QHBoxLayout()
        self.b_auto = QPushButton("Auto")
        self.b_auto.setToolTip("Reset all levers to automatic values for this image.")
        self.b_auto.clicked.connect(self.auto_levers)
        top.addWidget(self.b_auto)
        self.b_export = QPushButton("Export…")
        self.b_export.setStyleSheet("font-weight:bold; padding:6px;")
        self.b_export.clicked.connect(self.export)
        top.addWidget(self.b_export)
        rl.addLayout(top)
        self.cb_crop = QCheckBox("Crop stacking edges")
        self.cb_crop.setChecked(True)
        self.cb_crop.toggled.connect(lambda v: self._lever_changed("crop", v))
        rl.addWidget(self.cb_crop)
        for title, items in LEVERS:
            box = QGroupBox(title)
            bl = QVBoxLayout(box)
            bl.setSpacing(2)
            for attr, label, lo, hi, dec, tip in items:
                lv = Lever(attr, label, lo, hi, dec, tip)
                lv.changed.connect(self._lever_changed)
                self.levers[attr] = lv
                bl.addWidget(lv)
            rl.addWidget(box)
        hint = QLabel("Tip: double-click a slider to reset it.")
        hint.setStyleSheet("color:#888;")
        rl.addWidget(hint)
        rl.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(right)
        scroll.setMinimumWidth(340)
        self.adjust_panel = right
        dock_r = QDockWidget("Adjustments", self)
        dock_r.setObjectName("adjust")
        dock_r.setWidget(scroll)
        dock_r.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        self.addDockWidget(Qt.RightDockWidgetArea, dock_r)

        # bottom: log
        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumBlockCount(5000)
        dock_b = QDockWidget("Log", self)
        dock_b.setObjectName("log")
        dock_b.setWidget(self.log_box)
        self.addDockWidget(Qt.BottomDockWidgetArea, dock_b)
        self.resizeDocks([dock_b], [130], Qt.Vertical)
        self.resizeDocks([dock_l, dock_r], [360, 360], Qt.Horizontal)
        self._update_out_label()

    def _build_menu(self):
        m = self.menuBar().addMenu("&File")
        for text, slot, key in (
            ("Open raw folder…", self.open_folder, QKeySequence.Open),
            ("Open stacked image…", self.open_stack, "Ctrl+Shift+O"),
            ("Export image…", self.export, "Ctrl+E"),
            ("Save linear stack (FITS)…", self.save_linear, "Ctrl+S"),
            ("Combine with Seestar stacks…", self.combine_stacks, "Ctrl+K"),
        ):
            a = QAction(text, self)
            a.setShortcut(key)
            a.triggered.connect(slot)
            m.addAction(a)
        m.addSeparator()
        q = QAction("Quit", self)
        q.setShortcut(QKeySequence.Quit)
        q.triggered.connect(self.close)
        m.addAction(q)
        h = self.menuBar().addMenu("&Help")
        a = QAction("About", self)
        a.triggered.connect(self.about)
        h.addAction(a)

    # -- helpers -----------------------------------------------------------
    def log(self, msg: str):
        self.log_box.appendPlainText(f"[{time.strftime('%H:%M:%S')}] {msg}")

    def _error(self, title, msg):
        self.log(f"ERROR: {title}: {msg.splitlines()[0] if msg else ''}")
        QMessageBox.critical(self, title, msg[:3000])

    def output_dir(self) -> str:
        d = self.settings.value("output_dir", "")
        if not d:
            d = os.path.join(os.path.expanduser("~"), "Pictures", "StarStax")
        return d

    def _update_out_label(self):
        self.out_label.setText(f"Output: {self.output_dir()}")

    def choose_output(self):
        d = QFileDialog.getExistingDirectory(self, "Output folder", self.output_dir())
        if d:
            self.settings.setValue("output_dir", d)
            self._update_out_label()

    def _enable_processing(self, on: bool):
        self.adjust_panel.setEnabled(on)
        self.b_export.setEnabled(on)

    def _set_levers(self, p: Params):
        for attr, lv in self.levers.items():
            lv.default = getattr(Params(), attr)
            lv.set_value(getattr(p, attr))
        self.cb_crop.blockSignals(True)
        self.cb_crop.setChecked(p.crop)
        self.cb_crop.blockSignals(False)

    # -- source ------------------------------------------------------------
    def open_folder(self):
        start = self.settings.value("last_folder", os.path.expanduser("~"))
        d = QFileDialog.getExistingDirectory(self, "Seestar raw folder (Light_*.fit)", start)
        if not d:
            return
        self.settings.setValue("last_folder", d)
        self.load_folder(d)

    def load_folder(self, d: str):
        self.stacker = Stacker(d, log=self.log)
        groups = self.stacker.scan(self.sp_threads.value())
        self.group_combo.clear()
        if not groups:
            self.src_label.setText(f"{d}\nNo Light_*.fit frames found.")
            self.b_stack.setEnabled(False)
            return
        for key, fr in groups.items():
            self.group_combo.addItem(f"{key}  ({len(fr)} frames)", key)
        all_f = [f for g in groups.values() for f in g]
        total = sum(f.exposure for f in all_f)
        nights = sorted({f.date[:10] for f in all_f if f.date})
        obj = next((f.object for f in all_f if f.object), "")
        self.src_label.setText(f"{d}\n{obj}  ·  {len(all_f)} frames  ·  {total / 3600:.2f} h  ·  "
                               f"{len(nights)} night(s)")
        self.b_stack.setEnabled(True)
        self.log(f"Loaded folder {d}: {len(all_f)} light frames in {len(groups)} group(s)")
        self.table.setRowCount(0)

    def open_stack(self):
        start = self.settings.value("last_stack_dir", self.output_dir())
        path, _ = QFileDialog.getOpenFileName(
            self, "Open stacked image", start,
            "Images (*.fit *.fits *.fts *.tif *.tiff *.png);;All files (*)")
        if not path:
            return
        self.settings.setValue("last_stack_dir", os.path.dirname(path))
        try:
            img, cov, hdr = load_stack(path)
        except Exception:  # noqa: BLE001
            self._error("Could not open image", traceback.format_exc())
            return
        meta = meta_from_header(hdr)
        self.log(f"Opened stack {path}  {img.shape[1]}x{img.shape[0]}")
        self._set_stack(img, cov, meta, os.path.splitext(os.path.basename(path))[0], path)

    # -- stacking ----------------------------------------------------------
    def _config(self) -> StackConfig:
        return StackConfig(
            threads=self.sp_threads.value(), auto_reject=self.cb_reject.isChecked(),
            keep_percent=float(self.sp_keep.value()), kappa=self.sp_kappa.value(),
            weighting=self.cb_weight.isChecked(), fixed_pattern=self.cb_fpn.isChecked(),
            hot_pixels=self.cb_fpn.isChecked(), group=self.group_combo.currentData(),
            drizzle=float(self.cmb_drizzle.currentData() or 0.0), pixfrac=self.sp_pixfrac.value(),
        )

    def start_stack(self):
        if not self.stacker or (self.stack_thread and self.stack_thread.isRunning()):
            return
        self.settings.setValue("threads", self.sp_threads.value())
        self.settings.setValue("drizzle", float(self.cmb_drizzle.currentData() or 0.0))
        self.settings.setValue("pixfrac", self.sp_pixfrac.value())
        self.stack_thread = StackThread(self.stacker, self._config())
        self.stack_thread.progress.connect(self._on_progress)
        self.stack_thread.log.connect(self.log)
        self.stack_thread.done.connect(self._on_stacked)
        self.stack_thread.failed.connect(self._on_stack_failed)
        self.b_stack.setEnabled(False)
        self.b_cancel.setEnabled(True)
        self.t_stack = time.time()
        self._stack_log_from = self.log_box.blockCount()
        cfg = self._config()
        self.log(f"Stack settings: drizzle {'off' if not cfg.drizzle else f'{cfg.drizzle:g}x'}"
                 f"{f' (drop size {cfg.pixfrac:.2f})' if cfg.drizzle else ''}, keep best "
                 f"{cfg.keep_percent:g}%, kappa {cfg.kappa:g}, auto-reject {cfg.auto_reject}, "
                 f"weighting {cfg.weighting}, hot pixels {cfg.fixed_pattern}, threads {cfg.threads}")
        self.stack_thread.start()

    def cancel_stack(self):
        if self.stack_thread:
            self.stack_thread.cancel.set()
        if self.combine_thread:
            self.combine_thread.cancel.set()

    def _on_progress(self, label, done, total):
        self.progress.setMaximum(total)
        self.progress.setValue(done)
        self.progress.setFormat(f"{label}  {done}/{total}")

    def _on_stack_failed(self, msg):
        self.b_stack.setEnabled(True)
        self.b_cancel.setEnabled(False)
        self.progress.setFormat("")
        self.progress.setValue(0)
        if msg == "Cancelled.":
            self.log("Stacking cancelled")
        else:
            self._error("Stacking failed", msg)

    def _on_stacked(self, res):
        self.b_stack.setEnabled(True)
        self.b_cancel.setEnabled(False)
        self.progress.setFormat(f"Done in {time.time() - self.t_stack:.0f}s")
        self._fill_table(res.frames)
        obj = (res.meta.get("OBJECT") or "stack").replace(" ", "")
        stamp = time.strftime("%Y%m%d-%H%M%S")
        dz = res.meta.get("DRIZZLE")
        name = (f"{obj}_{res.meta.get('STACKCNT')}x{res.meta.get('EXPOSURE', 0):g}s"
                f"{f'_drizzle{dz:g}x' if dz else ''}_{stamp}")
        out = os.path.join(self.output_dir(), obj)
        try:
            os.makedirs(out, exist_ok=True)
            path = os.path.join(out, name + ".fit")
            save_stack(res, path)
            self.log(f"Linear stack saved: {path}")
            # keep a record of how this stack was made, next to it
            lines = self.log_box.toPlainText().splitlines()[getattr(self, "_stack_log_from", 0):]
            with open(os.path.join(out, name + ".log"), "w", encoding="utf-8") as fh:
                fh.write(f"Source: {self.stacker.folder if self.stacker else ''}\n")
                fh.write("\n".join(lines) + "\n")
        except Exception as e:  # noqa: BLE001
            self.log(f"Could not save linear stack: {e}")
        self._set_stack(res.image, res.coverage, res.meta, name)

    def _fill_table(self, frames):
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(frames))
        for i, f in enumerate(frames):
            vals = [f.name, f.n_stars, round(f.fwhm, 2), round(1 - f.ellip, 2),
                    round(f.flux_ratio, 2), round(f.weight, 2),
                    "✓" if f.accepted else f.reject_reason or "rejected"]
            for j, v in enumerate(vals):
                it = QTableWidgetItem()
                it.setData(Qt.DisplayRole, v)
                if not f.accepted:
                    it.setForeground(QColor(230, 120, 110))
                self.table.setItem(i, j, it)
        self.table.setSortingEnabled(True)

    # -- processing --------------------------------------------------------
    def _set_stack(self, img, cov, meta, name, path=""):
        self.result = (img, cov, meta, name)
        self.stack_path = path
        self.proc = Processor(img, cov, meta)
        try:
            self.params = self.proc.auto_params()
        except Exception:  # noqa: BLE001
            self.params = Params()
        self._set_levers(self.params)
        self.log(f"Auto settings for a {getattr(self.proc, 'field_type', 'generic')} image")
        self.render_thread.set_processor(self.proc)
        self._enable_processing(True)
        self.b_combine.setEnabled(True)
        self.placeholder.hide()
        self.viewer.show()
        self.viewer._full_size = None
        info = []
        if meta.get("OBJECT"):
            info.append(str(meta["OBJECT"]))
        if meta.get("STACKCNT"):
            info.append(f"{meta['STACKCNT']} frames")
        if meta.get("EXPTIME"):
            info.append(f"{float(meta['EXPTIME']) / 60:.1f} min")
        if meta.get("DRIZZLE"):
            info.append(f"drizzle {float(meta['DRIZZLE']):g}×")
        if meta.get("COMBINED"):
            info.append(f"incl. {int(meta['COMBINED'])} in-camera stack(s)")
        self.setWindowTitle(f"{APP} - {' · '.join(info) or name}")
        self._request_render()

    def combine_stacks(self):
        if not self.result or (self.combine_thread and self.combine_thread.isRunning()):
            return
        if self.stack_thread and self.stack_thread.isRunning():
            return
        img, cov, meta, name = self.result
        sessions = cb.sessions_from_meta(meta)
        # the raw folder this stack came from: the one open (if it is the same target)
        # or the one its .log names
        folder = cb.logged_source(self.stack_path) if self.stack_path else ""
        if not folder and self.stacker and self.stacker.frames and \
                cb.same_object(meta.get("OBJECT"), self.stacker.frames[0].object):
            folder = self.stacker.folder
        cands = cb.find_candidates(folder) if folder else []
        start = os.path.dirname(cands[0].path) if cands else \
            self.settings.value("last_combine_dir", folder or self.output_dir())
        dlg = CombineDialog(self, cands, meta, sessions, start, [folder])
        if dlg.exec() != QDialog.Accepted:
            return
        chosen = dlg.chosen()
        if not chosen:
            return
        self.settings.setValue("last_combine_dir", dlg.start_dir)
        self._stack_log_from = self.log_box.blockCount()
        self.log(f"Combining {name} with: " + ", ".join(s.name for s in chosen))
        self.combine_thread = CombineThread(img, cov, meta, chosen, dlg.sessions,
                                            self.sp_threads.value())
        self.combine_thread.progress.connect(self._on_progress)
        self.combine_thread.log.connect(self.log)
        self.combine_thread.done.connect(lambda res: self._on_combined(res, chosen, name))
        self.combine_thread.failed.connect(self._on_combine_failed)
        self.b_combine.setEnabled(False)
        self.b_stack.setEnabled(False)
        self.t_stack = time.time()
        self.b_cancel.setEnabled(True)
        self.combine_thread.start()

    def _on_combine_failed(self, msg):
        self.b_cancel.setEnabled(False)
        self.b_combine.setEnabled(True)
        self.b_stack.setEnabled(self.stacker is not None)
        self.progress.setFormat("")
        if msg == "Cancelled.":
            self.log("Combining cancelled")
        else:
            self._error("Combining failed", msg)

    def _on_combined(self, res, chosen, base_name):
        self.b_cancel.setEnabled(False)
        self.b_combine.setEnabled(True)
        self.b_stack.setEnabled(self.stacker is not None)
        self.progress.setFormat(f"Combined in {time.time() - self.t_stack:.0f}s")
        for s in chosen:
            self.log(f"  {s.name}: {s.status}"
                     + (f" ({s.weight_share * 100:.0f}% of the weight)" if s.weight_share else ""))
        obj = (res.meta.get("OBJECT") or "stack").replace(" ", "")
        stamp = time.strftime("%Y%m%d-%H%M%S")
        dz = res.meta.get("DRIZZLE")
        name = (f"{obj}_{res.meta.get('STACKCNT')}x{res.meta.get('EXPOSURE', 0) or 10:g}s"
                f"{f'_drizzle{dz:g}x' if dz else ''}_combined_{stamp}")
        out = os.path.join(self.output_dir(), obj)
        try:
            os.makedirs(out, exist_ok=True)
            path = os.path.join(out, name + ".fit")
            save_stack(res, path)
            self.log(f"Combined stack saved: {path}")
            lines = self.log_box.toPlainText().splitlines()[getattr(self, "_stack_log_from", 0):]
            with open(os.path.join(out, name + ".log"), "w", encoding="utf-8") as fh:
                fh.write(f"Combined from: {base_name}\nNote: {cb.CAVEAT}\n")
                fh.write("\n".join(lines) + "\n")
        except Exception as e:  # noqa: BLE001
            self.log(f"Could not save combined stack: {e}")
        self._set_stack(res.image, res.coverage, res.meta, name)

    def auto_levers(self):
        if not self.proc:
            return
        self.params = self.proc.auto_params()
        self._set_levers(self.params)
        self._request_render()

    def _lever_changed(self, attr, value):
        if attr == "gradient_degree":
            value = int(value)
        elif attr == "crop":
            value = bool(value)
        setattr(self.params, attr, value)
        self.debounce.start(400 if attr in HEAVY else 60)

    def _request_render(self):
        if not self.proc:
            return
        self.token += 1
        self.render_thread.request(self.params, self.view_combo.currentText(), self.token)

    def _on_rendered(self, token, img, scale):
        if token != self.token:
            return
        self.viewer.set_image(img, scale)

    def export(self):
        if not self.proc:
            return
        name = self.result[3] if self.result else "image"
        d = os.path.join(self.output_dir(), str((self.result[2] or {}).get("OBJECT") or "").replace(" ", ""))
        os.makedirs(d, exist_ok=True)
        path, flt = QFileDialog.getSaveFileName(
            self, "Export image", os.path.join(d, name + ".tif"),
            "16-bit TIFF + JPEG (*.tif);;16-bit TIFF (*.tif);;16-bit PNG (*.png);;JPEG (*.jpg)")
        if not path:
            return
        paths = [path]
        if flt.startswith("16-bit TIFF + JPEG"):
            paths.append(os.path.splitext(path)[0] + ".jpg")
        self.b_export.setEnabled(False)
        self.statusBar().showMessage("Exporting full resolution…")
        self.export_thread = ExportThread(self.proc, self.params, paths)
        self.export_thread.done.connect(self._exported)
        self.export_thread.failed.connect(lambda m: (self.b_export.setEnabled(True),
                                                     self._error("Export failed", m)))
        self.export_thread.start()

    def _exported(self, paths):
        self.b_export.setEnabled(True)
        self.log(f"Exported:\n{paths}")
        self.statusBar().showMessage("Export complete", 5000)

    def save_linear(self):
        if not self.result:
            return
        img, cov, meta, name = self.result
        path, _ = QFileDialog.getSaveFileName(self, "Save linear stack",
                                              os.path.join(self.output_dir(), name + ".fit"),
                                              "FITS (*.fit)")
        if path:
            from .stacker import StackResult
            save_stack(StackResult(img, cov if cov is not None else np.ones(img.shape[:2], np.float32),
                                   [], meta or {}), path)
            self.log(f"Saved {path}")

    def about(self):
        QMessageBox.about(self, APP, f"<b>{APP} {__version__}</b><br>Stacking and processing for "
                          "Seestar S50 raw frames.<br><br>Star-aware processing: stars are "
                          "separated from the target so nebulae and galaxies can be stretched "
                          "and enhanced without bloating the stars.")

    def closeEvent(self, ev):
        self.settings.setValue("geometry", self.saveGeometry())
        if self.stack_thread and self.stack_thread.isRunning():
            self.stack_thread.cancel.set()
            self.stack_thread.wait(5000)
        self.render_thread.stop()
        self.render_thread.wait(3000)
        super().closeEvent(ev)


def dark_palette(app: QApplication):
    app.setStyle("Fusion")
    p = QPalette()
    base, alt, text = QColor(32, 33, 36), QColor(42, 44, 48), QColor(220, 220, 220)
    p.setColor(QPalette.Window, base)
    p.setColor(QPalette.WindowText, text)
    p.setColor(QPalette.Base, QColor(24, 25, 28))
    p.setColor(QPalette.AlternateBase, alt)
    p.setColor(QPalette.ToolTipBase, alt)
    p.setColor(QPalette.ToolTipText, text)
    p.setColor(QPalette.Text, text)
    p.setColor(QPalette.Button, alt)
    p.setColor(QPalette.ButtonText, text)
    p.setColor(QPalette.Highlight, QColor(70, 110, 180))
    p.setColor(QPalette.HighlightedText, Qt.white)
    p.setColor(QPalette.Disabled, QPalette.Text, QColor(110, 110, 110))
    p.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(110, 110, 110))
    p.setColor(QPalette.Disabled, QPalette.WindowText, QColor(110, 110, 110))
    app.setPalette(p)


META_KEYS = ("OBJECT", "FILTER", "STACKCNT", "EXPTIME", "EXPOSURE", "DATE-OBS", "DRIZZLE",
             "PIXFRAC", "NSESS", "COMBINED", "CMBNOTE")


def meta_from_header(hdr: dict) -> dict:
    meta = {k: hdr.get(k) for k in META_KEYS if hdr.get(k) is not None}
    meta.update({k: v for k, v in hdr.items() if k.startswith(("SESS", "CMB"))})
    return meta


def main(argv=None):
    argv = argv if argv is not None else sys.argv
    app = QApplication(argv)
    app.setApplicationName(APP)
    dark_palette(app)
    w = MainWindow()
    w.show()
    if len(argv) > 1 and os.path.isdir(argv[1]):
        w.load_folder(argv[1])
    elif len(argv) > 1 and os.path.isfile(argv[1]):
        img, cov, hdr = load_stack(argv[1])
        w._set_stack(img, cov, meta_from_header(hdr),
                     os.path.splitext(os.path.basename(argv[1]))[0], argv[1])
    return app.exec()
