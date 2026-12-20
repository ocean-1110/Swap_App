"""PySide6 desktop GUI."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np
from PySide6.QtCore import QObject, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QIcon, QImage, QPixmap
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QComboBox, QFileDialog, QFormLayout, QGroupBox,
                               QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow,
                               QMessageBox, QProgressDialog, QPushButton, QRadioButton, QScrollArea, QSizePolicy,
                               QSlider, QSpinBox, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from . import __version__, models
from .camera import list_cameras
from .engine import Engine
from .paths import ROOT
from .pipeline import read_image, required_files
from .runtime import DEVICE_LABELS, available_devices, best_device
from .settings import Settings

RESOLUTIONS = [(640, 480), (960, 540), (1280, 720), (1920, 1080)]

PRESETS = {
    "Fastest (any GPU / CPU)": dict(swapper="inswapper_128_fp16", pixel_boost=128, detector_size=320, color_match=True,
                                    mouth_mask=False, expression_restore=False, occlusion=False, region_mask=False,
                                    enhance=False, sharpen=0.0),
    "Balanced (GTX 1660 / RTX 3050+)": dict(swapper="inswapper_128_fp16", pixel_boost=256, detector_size=320,
                                            color_match=True, mouth_mask=True, landmarker="fan_68_5",
                                            expression_restore=False, occlusion=False, region_mask=False,
                                            enhance=True, enhancer="gpen_bfr_256", enhance_blend=0.6, sharpen=0.0),
    "Best quality (RTX 3070 / 4060+)": dict(swapper="hyperswap_1a_256", pixel_boost=256, detector_size=320,
                                            color_match=True, mouth_mask=False, expression_restore=True,
                                            expression_factor=0.8, expression_eyes=True, expression_lips=True,
                                            occlusion=True, occluder="xseg_1", region_mask=False,
                                            enhance=True, enhancer="gpen_bfr_512", enhance_blend=0.7, sharpen=0.0),
}

STYLE = """
QWidget { background: #1e1f24; color: #e6e6e6; font-size: 10pt; }
QGroupBox { border: 1px solid #3a3c45; border-radius: 6px; margin-top: 10px; padding-top: 6px; }
QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; color: #9fb4ff; }
QPushButton { background: #2d3040; border: 1px solid #454a5e; border-radius: 5px; padding: 6px 12px; }
QPushButton:hover { background: #383c50; }
QPushButton#primary { background: #3d63dd; border-color: #3d63dd; font-weight: bold; }
QPushButton#primary:hover { background: #4b70ea; }
QPushButton#danger { background: #b43a3a; border-color: #b43a3a; font-weight: bold; }
QComboBox, QLineEdit, QSpinBox { background: #2a2c34; border: 1px solid #454a5e; border-radius: 4px; padding: 3px 6px; }
QTabWidget::pane { border: 1px solid #3a3c45; border-radius: 6px; }
QTabBar::tab { background: #2a2c34; padding: 6px 10px; border-top-left-radius: 5px; border-top-right-radius: 5px; }
QTabBar::tab:selected { background: #3d63dd; }
QSlider::groove:horizontal { height: 4px; background: #454a5e; border-radius: 2px; }
QSlider::handle:horizontal { background: #9fb4ff; width: 14px; margin: -6px 0; border-radius: 7px; }
QListWidget, QTableWidget { background: #24262d; border: 1px solid #3a3c45; }
QLabel#hint { color: #9a9ca8; font-size: 9pt; }
QLabel#preview { background: #111216; border-radius: 8px; }
"""


def hint(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setObjectName("hint")
    lbl.setWordWrap(True)
    return lbl


class Slider(QWidget):
    """Horizontal slider for a float range with a value label."""
    changed = Signal(float)

    def __init__(self, lo: float, hi: float, step: float, value: float, fmt: str = "{:.2f}") -> None:
        super().__init__()
        self.lo, self.step, self.fmt = lo, step, fmt
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, int(round((hi - lo) / step)))
        self.label = QLabel()
        self.label.setMinimumWidth(42)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.label)
        self.slider.valueChanged.connect(self._on)
        self.set(value)

    def value(self) -> float:
        return round(self.lo + self.slider.value() * self.step, 4)

    def set(self, v: float) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(int(round((v - self.lo) / self.step)))
        self.slider.blockSignals(False)
        self.label.setText(self.fmt.format(self.value()))

    def _on(self, _):
        self.label.setText(self.fmt.format(self.value()))
        self.changed.emit(self.value())


class Bridge(QObject):
    """Moves engine callbacks (worker thread) onto the GUI thread."""
    frame = Signal(object, object, object)
    status = Signal(str)
    error = Signal(str)
    sources = Signal(int)
    running = Signal(bool)


class Downloader(QThread):
    progress = Signal(str, int, int, int, int)   # key, done, total, index, count
    failed = Signal(str)

    def __init__(self, keys: List[str]) -> None:
        super().__init__()
        self.keys = keys
        self.cancelled = False

    def run(self) -> None:
        for i, key in enumerate(self.keys):
            try:
                models.download(key, lambda k, d, t: self.progress.emit(k, d, t, i, len(self.keys)),
                                cancel=lambda: self.cancelled)
            except Exception as exc:
                if not self.cancelled:
                    self.failed.emit(str(exc))
                return


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"Live FaceSwap {__version__}")
        self.resize(1400, 860)
        self.s = Settings.load()
        if self.s.device not in ["auto"] + available_devices():
            self.s.device = "auto"
        self._building = True
        self._running = False
        self._view = "swapped"
        self._last_output: Optional[np.ndarray] = None

        self.bridge = Bridge()
        self.bridge.frame.connect(self._on_frame)
        self.bridge.status.connect(self._on_status)
        self.bridge.error.connect(self._on_error)
        self.bridge.sources.connect(self._on_sources)
        self.bridge.running.connect(self._on_running)
        self.engine = Engine(self.bridge.frame.emit, self.bridge.status.emit, self.bridge.error.emit,
                             self.bridge.sources.emit, self.bridge.running.emit)

        self._apply_timer = QTimer(self, singleShot=True, interval=200)
        self._apply_timer.timeout.connect(self._push_settings)

        central = QWidget()
        root = QHBoxLayout(central)
        root.addLayout(self._build_preview(), 3)
        root.addWidget(self._build_tabs(), 2)
        self.setCentralWidget(central)
        self.statusBar().showMessage("Ready. Add a source photo, pick your camera, press Start.")
        self._building = False
        self._refresh_cameras()
        QTimer.singleShot(100, self._first_run)

    # ================================================================ layout
    def _build_preview(self) -> QVBoxLayout:
        lay = QVBoxLayout()
        self.preview = QLabel("Preview")
        self.preview.setObjectName("preview")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.preview.setMinimumSize(480, 300)
        lay.addWidget(self.preview, 1)

        bar = QHBoxLayout()
        self.start_btn = QPushButton("Start")
        self.start_btn.setObjectName("primary")
        self.start_btn.setMinimumWidth(120)
        self.start_btn.clicked.connect(self._toggle_start)
        bar.addWidget(self.start_btn)

        self.vcam_chk = QCheckBox("Send to virtual camera")
        self.vcam_chk.setChecked(self.s.virtual_cam)
        self.vcam_chk.toggled.connect(lambda v: self._set("virtual_cam", v))
        bar.addWidget(self.vcam_chk)

        bar.addWidget(QLabel("View:"))
        self.view_combo = QComboBox()
        self.view_combo.addItems(["Swapped", "Original", "Side by side"])
        self.view_combo.currentIndexChanged.connect(lambda i: setattr(self, "_view", ["swapped", "original", "split"][i]))
        bar.addWidget(self.view_combo)

        snap = QPushButton("Snapshot")
        snap.clicked.connect(self._snapshot)
        bar.addWidget(snap)
        bar.addStretch(1)
        lay.addLayout(bar)

        self.stats = QLabel("")
        self.stats.setObjectName("hint")
        lay.addWidget(self.stats)
        return lay

    def _build_tabs(self) -> QTabWidget:
        tabs = QTabWidget()
        tabs.setMinimumWidth(560)
        for title, builder in [("Source", self._tab_source), ("Camera", self._tab_camera), ("Quality", self._tab_quality),
                               ("Eyes/Lips", self._tab_eyes_lips), ("Enhance", self._tab_enhance),
                               ("Output", self._tab_output), ("Backend", self._tab_backend), ("Models", self._tab_models)]:
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(builder())
            tabs.addTab(scroll, title)
        return tabs

    # --- helpers to bind widgets to settings
    def _set(self, key: str, value) -> None:
        if self._building:
            return
        setattr(self.s, key, value)
        self._apply_timer.start()

    def _combo(self, key: str, items: List[tuple], on_change: Optional[Callable] = None) -> QComboBox:
        box = QComboBox()
        for value, label in items:
            box.addItem(label, value)
        idx = box.findData(getattr(self.s, key))
        box.setCurrentIndex(max(idx, 0))

        def changed(_):
            self._set(key, box.currentData())
            if on_change:
                on_change()
        box.currentIndexChanged.connect(changed)
        return box

    def _check(self, key: str, text: str) -> QCheckBox:
        chk = QCheckBox(text)
        chk.setChecked(bool(getattr(self.s, key)))
        chk.toggled.connect(lambda v: self._set(key, v))
        return chk

    def _slider(self, key: str, lo: float, hi: float, step: float, fmt: str = "{:.2f}") -> Slider:
        sl = Slider(lo, hi, step, float(getattr(self.s, key)), fmt)
        sl.changed.connect(lambda v: self._set(key, int(v) if fmt == "{:.0f}" else v))
        return sl

    # --- tabs
    def _tab_source(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.addWidget(hint("Pick the face you want to wear. Add 1-5 clear, front-facing photos of the SAME person "
                           "(different angles/lighting). Their identities are averaged for a more stable result."))
        row = QHBoxLayout()
        add = QPushButton("Add photos...")
        add.clicked.connect(self._add_sources)
        clear = QPushButton("Clear")
        clear.clicked.connect(lambda: self._set_sources([]))
        row.addWidget(add)
        row.addWidget(clear)
        row.addStretch(1)
        lay.addLayout(row)
        self.source_list = QListWidget()
        self.source_list.setViewMode(QListWidget.IconMode)
        self.source_list.setIconSize(QSize(120, 120))
        self.source_list.setResizeMode(QListWidget.Adjust)
        self.source_list.setMinimumHeight(300)
        lay.addWidget(self.source_list)
        n = len(self.s.source_images)
        self.source_status = QLabel(f"{n} photo(s) selected." if n else "No source photo yet.")
        lay.addWidget(self.source_status)
        lay.addWidget(hint("Only use the face of someone who has agreed to it - e.g. your friends, with their OK."))
        lay.addStretch(1)
        self._fill_source_list()
        return w

    def _tab_camera(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        row = QHBoxLayout()
        self.cam_combo = QComboBox()
        self.cam_combo.currentIndexChanged.connect(self._camera_selected)
        refresh = QPushButton("Refresh")
        refresh.clicked.connect(self._refresh_cameras)
        row.addWidget(self.cam_combo, 1)
        row.addWidget(refresh)
        form.addRow("Camera", row)
        video = QPushButton("Use a video file instead...")
        video.clicked.connect(self._pick_video)
        form.addRow("", video)
        res = self._combo_resolution("camera_width", "camera_height")
        form.addRow("Resolution", res)
        fps = QSpinBox()
        fps.setRange(10, 60)
        fps.setValue(self.s.camera_fps)
        fps.valueChanged.connect(lambda v: self._set("camera_fps", v))
        form.addRow("FPS", fps)
        form.addRow("", self._check("mirror", "Mirror image (selfie view)"))
        form.addRow(hint("Tip: 1280x720 is the best balance. Higher input resolution mainly costs detection time; "
                         "the face itself is processed at the model resolution."))
        return w

    def _combo_resolution(self, wkey: str, hkey: str) -> QComboBox:
        box = QComboBox()
        for w_, h_ in RESOLUTIONS:
            box.addItem(f"{w_} x {h_}", (w_, h_))
        idx = box.findData((getattr(self.s, wkey), getattr(self.s, hkey)))
        box.setCurrentIndex(idx if idx >= 0 else 2)

        def changed(_):
            w_, h_ = box.currentData()
            if not self._building:
                setattr(self.s, wkey, w_)
                self._set(hkey, h_)
        box.currentIndexChanged.connect(changed)
        return box

    def _tab_quality(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        pre = QGroupBox("Preset")
        pl = QHBoxLayout(pre)
        self.preset_combo = QComboBox()
        self.preset_combo.addItem("- choose a preset -")
        self.preset_combo.addItems(list(PRESETS))
        apply_btn = QPushButton("Apply")
        apply_btn.clicked.connect(self._apply_preset)
        pl.addWidget(self.preset_combo, 1)
        pl.addWidget(apply_btn)
        lay.addWidget(pre)

        g = QGroupBox("Face swap model")
        f = QFormLayout(g)
        self.swapper_combo = self._combo("swapper", [(k, v.label) for k, v in models.SWAPPERS.items()],
                                         on_change=self._swapper_changed)
        f.addRow("Model", self.swapper_combo)
        self.swapper_note = hint("")
        f.addRow(self.swapper_note)
        self.boost_combo = QComboBox()
        self.boost_combo.currentIndexChanged.connect(lambda _: self._set("pixel_boost", self.boost_combo.currentData())
                                                     if self.boost_combo.currentData() else None)
        f.addRow("Pixel boost", self.boost_combo)
        f.addRow(hint("Pixel boost runs the model on tiles for a sharper face. 2x boost = 4x the swap cost."))
        f.addRow("Identity strength", self._slider("swap_weight", 0.0, 1.0, 0.05))
        f.addRow(hint("0.5 = neutral. Higher looks more like the source but can look less natural."))
        f.addRow("", self._check("color_match", "Match skin tone & lighting to camera"))
        f.addRow("Sharpen", self._slider("sharpen", 0.0, 1.0, 0.05))
        lay.addWidget(g)

        g2 = QGroupBox("Face detection & tracking")
        f2 = QFormLayout(g2)
        f2.addRow("Detector", self._combo("detector", [("scrfd_2.5g", "SCRFD 2.5G (fast, accurate)"),
                                                        ("yoloface_8n", "YOLOFace 8n (robust angles)")]))
        f2.addRow("Detector size", self._combo("detector_size", [(160, "160 (fastest)"), (320, "320 (recommended)"),
                                                                  (480, "480"), (640, "640 (small / far faces)")]))
        f2.addRow("Faces", self._combo("face_mode", [("largest", "Largest face only"), ("all", "All faces")]))
        f2.addRow("Anti-jitter", self._slider("smoothing", 0.0, 1.0, 0.05))
        f2.addRow(hint("One-Euro smoothing of face landmarks: removes shaking without lagging fast moves."))
        lay.addWidget(g2)
        lay.addStretch(1)
        self._swapper_changed()
        return w

    def _tab_eyes_lips(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        g = QGroupBox("Lips: mouth pass-through (fast)")
        f = QFormLayout(g)
        f.addRow(self._check("mouth_mask", "Keep my real mouth (lips, teeth, tongue) from the camera"))
        f.addRow("Mouth area size", self._slider("mouth_mask_size", -0.2, 0.6, 0.05))
        f.addRow("Landmarks", self._combo("landmarker", [("fan_68_5", "FAN 68/5 (instant)"),
                                                          ("2dfan4", "2DFAN4 (precise, +5 ms GPU)")]))
        f.addRow(hint("Perfect lip-sync when talking. Uses landmark tracking only - almost free on any PC."))
        lay.addWidget(g)

        g2 = QGroupBox("Eyes + lips: expression restore (LivePortrait)")
        f2 = QFormLayout(g2)
        f2.addRow(self._check("expression_restore", "Re-apply my real expression to the swapped face"))
        f2.addRow("Strength", self._slider("expression_factor", 0.0, 1.0, 0.05))
        f2.addRow("", self._check("expression_eyes", "Eyes, gaze, blinks & eyebrows"))
        f2.addRow("", self._check("expression_lips", "Lips & mouth shape"))
        f2.addRow(hint("Swappers tend to freeze the eyes and soften the mouth. LivePortrait transfers your blinks, "
                       "gaze and mouth motion back onto the new face. Costs ~10-20 ms on an RTX GPU."))
        lay.addWidget(g2)

        g3 = QGroupBox("Occlusion & face parsing")
        f3 = QFormLayout(g3)
        f3.addRow(self._check("occlusion", "Keep hands / mic / glasses in front of the face"))
        f3.addRow("Occluder", self._combo("occluder", [("xseg_1", "XSeg 1"), ("xseg_2", "XSeg 2"), ("xseg_3", "XSeg 3")]))
        f3.addRow(self._check("region_mask", "Swap only face regions (skin, eyes, nose, lips...)"))
        f3.addRow("Parser", self._combo("parser", [("bisenet_resnet_18", "BiSeNet R18 (fast)"),
                                                    ("bisenet_resnet_34", "BiSeNet R34 (precise)")]))
        f3.addRow("Edge softness", self._slider("mask_blur", 0.0, 1.0, 0.05))
        f3.addRow("Top padding %", self._slider("mask_padding_top", 0, 40, 1, "{:.0f}"))
        f3.addRow("Bottom padding %", self._slider("mask_padding_bottom", 0, 40, 1, "{:.0f}"))
        lay.addWidget(g3)
        lay.addStretch(1)
        return w

    def _tab_enhance(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        f.addRow(self._check("enhance", "Enhance face (restore detail & sharpness)"))
        f.addRow("Model", self._combo("enhancer", [(k, v.label) for k, v in models.ENHANCERS.items()]))
        f.addRow("Blend", self._slider("enhance_blend", 0.0, 1.0, 0.05))
        f.addRow(hint("GPEN-BFR 256 adds ~5 ms on an RTX GPU and is the best choice for live use. "
                      "512-px models look sharper but cost 15-30 ms."))
        return w

    def _tab_output(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        f.addRow("Driver", self._combo("vcam_backend", [("obs", "OBS Virtual Camera"),
                                                        ("unitycapture", "Unity Capture")]))
        f.addRow("Output size", self._combo_resolution("output_width", "output_height"))
        f.addRow(hint("Windows apps (Zoom, Teams, Discord, Meet, OBS...) will list 'OBS Virtual Camera' as a webcam. "
                      "Install OBS Studio once to get the driver - OBS itself does not need to be running. "
                      "Do not start OBS's own 'Start Virtual Camera' at the same time."))
        f.addRow(self._check("show_label", "Show a small label on the output"))
        txt = QLineEdit(self.s.label_text)
        txt.textChanged.connect(lambda v: self._set("label_text", v))
        f.addRow("Label text", txt)
        f.addRow(hint("Keeping the label on lets people on the call know the video is altered."))
        return w

    def _tab_backend(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        g = QGroupBox("Where the AI runs")
        gl = QVBoxLayout(g)
        self.local_rb = QRadioButton("Local - free, runs on this PC's GPU/CPU (private, no internet needed)")
        self.remote_rb = QRadioButton("Remote GPU - paid, runs on a rented cloud GPU (for weak laptops)")
        grp = QButtonGroup(w)
        grp.addButton(self.local_rb)
        grp.addButton(self.remote_rb)
        (self.remote_rb if self.s.backend == "remote" else self.local_rb).setChecked(True)
        self.local_rb.toggled.connect(lambda v: self._set("backend", "local" if v else "remote"))
        gl.addWidget(self.local_rb)
        gl.addWidget(self.remote_rb)
        lay.addWidget(g)

        g1 = QGroupBox("Local device")
        f1 = QFormLayout(g1)
        devs = [("auto", f"Auto ({DEVICE_LABELS[best_device()]})")] + [(d, DEVICE_LABELS[d]) for d in available_devices()]
        f1.addRow("Device", self._combo("device", devs))
        gid = QSpinBox()
        gid.setRange(0, 7)
        gid.setValue(self.s.gpu_id)
        gid.valueChanged.connect(lambda v: self._set("gpu_id", v))
        f1.addRow("GPU index", gid)
        f1.addRow("Parallel frames", self._combo("parallel_frames", [(0, "Auto (2 on GPU, 1 on CPU)"), (1, "1 (lowest latency)"),
                                                                     (2, "2 (recommended for GPU)"), (3, "3 (max fps)"),
                                                                     (4, "4")]))
        f1.addRow(hint("Renders several frames at once so the GPU never waits for the CPU. "
                       "More = higher fps, slightly more delay (+1 frame each)."))
        f1.addRow(hint("Installed runtimes: " + ", ".join(available_devices()) +
                       ".  NVIDIA: run install.bat and choose CUDA.  AMD/Intel: choose DirectML."))
        lay.addWidget(g1)

        g2 = QGroupBox("Remote GPU server")
        f2 = QFormLayout(g2)
        url = QLineEdit(self.s.remote_url)
        url.textChanged.connect(lambda v: self._set("remote_url", v.strip()))
        f2.addRow("Server URL", url)
        tok = QLineEdit(self.s.remote_token)
        tok.setEchoMode(QLineEdit.Password)
        tok.textChanged.connect(lambda v: self._set("remote_token", v))
        f2.addRow("Token", tok)
        f2.addRow("JPEG quality", self._slider("remote_jpeg_quality", 50, 100, 1, "{:.0f}"))
        test = QPushButton("Test connection")
        test.clicked.connect(self._test_remote)
        f2.addRow("", test)
        f2.addRow(hint("Rent a GPU (RunPod, Vast.ai, Lambda, AWS g5...), run "
                       "'python -m faceswap.server --token YOURSECRET' there, and paste ws://IP:8765 here. "
                       "Adds network latency (~30-80 ms) but lets any PC use HyperSwap + LivePortrait + enhancer."))
        lay.addWidget(g2)
        lay.addStretch(1)
        return w

    def _tab_models(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.addWidget(hint(f"Models are stored in {models.MODELS_DIR}. Licenses: most face-swap weights are for "
                           "non-commercial / research use only."))
        self.model_table = QTableWidget(0, 5)
        self.model_table.setHorizontalHeaderLabels(["Model", "Size", "License", "Status", ""])
        self.model_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.model_table.verticalHeader().setVisible(False)
        self.model_table.setEditTriggers(QTableWidget.NoEditTriggers)
        lay.addWidget(self.model_table, 1)
        btn = QPushButton("Download everything needed for current settings")
        btn.clicked.connect(lambda: self._ensure_models(required_files(self.s), ask=False))
        lay.addWidget(btn)
        self._fill_model_table()
        return w

    # ============================================================== behaviour
    def _first_run(self) -> None:
        if self.s.device == "auto" and best_device() == "cpu" and self.s.swapper == "inswapper_128_fp16":
            # FP16 is very slow on CPU
            self.s.swapper = "inswapper_128"
            self.swapper_combo.setCurrentIndex(self.swapper_combo.findData("inswapper_128"))
        need = models.missing(required_files(self.s))
        if need:
            mb = sum(models.FILES[k].size_mb for k in need)
            if QMessageBox.question(self, "Download models",
                                    f"The basic models ({mb} MB) need to be downloaded once.\nDownload now?") \
                    == QMessageBox.Yes:
                self._ensure_models(need, ask=False)
        self.engine.apply_settings(self.s)

    def _ensure_models(self, keys: List[str], ask: bool = True) -> bool:
        need = models.missing(keys)
        if not need:
            return True
        mb = sum(models.FILES[k].size_mb for k in need)
        if ask and QMessageBox.question(self, "Download models",
                                        "These settings need models that are not downloaded yet:\n\n" +
                                        "\n".join(f"  {models.FILES[k].file}  ({models.FILES[k].size_mb} MB)" for k in need) +
                                        f"\n\nDownload {mb} MB now?") != QMessageBox.Yes:
            return False
        dlg = QProgressDialog("Downloading models...", "Cancel", 0, 1000, self)
        dlg.setWindowTitle("Downloading")
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        worker = Downloader(need)
        errors: List[str] = []

        def prog(key, done, total, i, n):
            frac = (i + (done / total if total else 0)) / n
            dlg.setValue(int(frac * 1000))
            dlg.setLabelText(f"{models.FILES[key].file}  ({i + 1}/{n})\n{done >> 20} / {total >> 20} MB")
        worker.progress.connect(prog)
        worker.failed.connect(errors.append)
        dlg.canceled.connect(lambda: setattr(worker, "cancelled", True))
        worker.start()
        while worker.isRunning():
            QApplication.processEvents()
            time.sleep(0.03)
        dlg.close()
        self._fill_model_table()
        if errors:
            QMessageBox.critical(self, "Download failed", errors[0])
            return False
        return not models.missing(keys)

    def _push_settings(self) -> None:
        if self.s.backend == "local":
            need = models.missing(required_files(self.s))
            if need and not self._ensure_models(need):
                self.statusBar().showMessage("Some features are disabled until their models are downloaded.")
                return
        self.s.save()
        self.engine.apply_settings(self.s)

    def _apply_preset(self) -> None:
        name = self.preset_combo.currentText()
        if name not in PRESETS:
            return
        values = dict(PRESETS[name])
        if values.get("swapper") == "inswapper_128_fp16" and best_device() == "cpu" and self.s.device in ("auto", "cpu"):
            values["swapper"] = "inswapper_128"
        for k, v in values.items():
            setattr(self.s, k, v)
        self.s.save()
        # rebuild the tab widgets so they show the new values
        tabs = self.centralWidget().layout().itemAt(1).widget()
        current = tabs.currentIndex()
        self._building = True
        new_tabs = self._build_tabs()
        self._building = False
        self.centralWidget().layout().replaceWidget(tabs, new_tabs)
        tabs.deleteLater()
        new_tabs.setCurrentIndex(current)
        self._refresh_cameras()
        self._push_settings()

    def _swapper_changed(self) -> None:
        spec = models.SWAPPERS[self.s.swapper]
        self.swapper_note.setText(spec.note or f"Native resolution {spec.size} px.")
        self.boost_combo.blockSignals(True)
        self.boost_combo.clear()
        for b in spec.boost_choices():
            self.boost_combo.addItem(f"{b} px" + (" (native)" if b == spec.size else f" ({b // spec.size}x)"), b)
        idx = self.boost_combo.findData(self.s.pixel_boost)
        if idx < 0:
            idx = 0
            self.s.pixel_boost = spec.size
        self.boost_combo.setCurrentIndex(idx)
        self.boost_combo.blockSignals(False)

    def _add_sources(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, "Choose source face photos", str(ROOT),
                                                "Images (*.jpg *.jpeg *.png *.webp *.bmp)")
        if files:
            self._set_sources(list(dict.fromkeys(self.s.source_images + files)))

    def _set_sources(self, paths: List[str]) -> None:
        self.s.source_images = paths
        self._fill_source_list()
        self.source_status.setText("Analysing..." if paths else "No source photo yet.")
        self._push_settings()

    def _fill_source_list(self) -> None:
        self.source_list.clear()
        for p in self.s.source_images:
            img = read_image(p)
            if img is None:
                continue
            h, w = img.shape[:2]
            scale = 120 / max(h, w)
            thumb = cv2.cvtColor(cv2.resize(img, (int(w * scale), int(h * scale))), cv2.COLOR_BGR2RGB)
            qimg = QImage(thumb.data, thumb.shape[1], thumb.shape[0], thumb.strides[0], QImage.Format_RGB888).copy()
            item = QListWidgetItem(QIcon(QPixmap.fromImage(qimg)), Path(p).name)
            item.setToolTip(p)
            self.source_list.addItem(item)

    def _refresh_cameras(self) -> None:
        self.cam_combo.blockSignals(True)
        self.cam_combo.clear()
        for cid, name in list_cameras():
            if "virtual" in name.lower() or "unity" in name.lower():
                continue   # never read back our own output
            self.cam_combo.addItem(name, cid)
        if not self.s.camera.isdigit():
            self.cam_combo.addItem(f"Video: {Path(self.s.camera).name}", self.s.camera)
        idx = self.cam_combo.findData(self.s.camera)
        self.cam_combo.setCurrentIndex(max(idx, 0))
        self.cam_combo.blockSignals(False)
        if self.cam_combo.count() and idx < 0:
            self._set("camera", self.cam_combo.currentData())

    def _camera_selected(self, _) -> None:
        if self.cam_combo.currentData() is not None:
            self._set("camera", self.cam_combo.currentData())

    def _pick_video(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Choose a video", str(ROOT), "Videos (*.mp4 *.mov *.avi *.mkv *.webm)")
        if f:
            self.s.camera = f
            self._refresh_cameras()
            self._set("camera", f)

    def _toggle_start(self) -> None:
        if self._running:
            self.engine.stop()
            return
        if not self.s.source_images:
            QMessageBox.information(self, "No source face", "Add at least one source face photo first (Source tab).")
            return
        if self.s.backend == "local" and not self._ensure_models(required_files(self.s)):
            return
        self._apply_timer.stop()
        self.s.save()
        self.engine.apply_settings(self.s)
        self.engine.start()
        self.start_btn.setEnabled(False)
        self.start_btn.setText("Starting...")

    def _test_remote(self) -> None:
        from .remote import RemoteClient
        c = RemoteClient()
        try:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            c.connect(self.s, self.s.source_images)
            QMessageBox.information(self, "Remote GPU", f"Connected. Server device: {c.device}, "
                                                        f"source photos with a face: {c.sources}")
        except Exception as exc:
            QMessageBox.critical(self, "Remote GPU", f"Connection failed:\n{exc}")
        finally:
            QApplication.restoreOverrideCursor()
            c.close()

    def _snapshot(self) -> None:
        if self._last_output is None:
            return
        out_dir = ROOT / "snapshots"
        out_dir.mkdir(exist_ok=True)
        path = out_dir / time.strftime("snapshot_%Y%m%d_%H%M%S.png")
        cv2.imencode(".png", self._last_output)[1].tofile(str(path))
        self.statusBar().showMessage(f"Saved {path}", 5000)

    def _fill_model_table(self) -> None:
        t = self.model_table
        t.setRowCount(len(models.FILES))
        for row, (key, mf) in enumerate(models.FILES.items()):
            t.setItem(row, 0, QTableWidgetItem(mf.file))
            t.setItem(row, 1, QTableWidgetItem(f"{mf.size_mb} MB"))
            t.setItem(row, 2, QTableWidgetItem(mf.license))
            t.setItem(row, 3, QTableWidgetItem("downloaded" if mf.exists() else "-"))
            btn = QPushButton("Get" if not mf.exists() else "OK")
            btn.setEnabled(not mf.exists())
            btn.clicked.connect(lambda _=False, k=key: self._ensure_models([k], ask=False))
            t.setCellWidget(row, 4, btn)
        t.resizeColumnsToContents()
        t.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)

    # ========================================================= engine events
    def _on_frame(self, original: np.ndarray, out: np.ndarray, timings: Dict) -> None:
        try:
            self._last_output = out
            if self._view == "original":
                img = original
            elif self._view == "split":
                h = min(original.shape[0], out.shape[0])
                img = np.hstack([cv2.resize(original, (int(original.shape[1] * h / original.shape[0]), h)),
                                 cv2.resize(out, (int(out.shape[1] * h / out.shape[0]), h))])
            else:
                img = out
            size = self.preview.size()
            scale = min(size.width() / img.shape[1], size.height() / img.shape[0])
            if scale < 1:
                img = cv2.resize(img, (max(int(img.shape[1] * scale), 1), max(int(img.shape[0] * scale), 1)),
                                 interpolation=cv2.INTER_AREA)
            img = np.ascontiguousarray(img)
            qimg = QImage(img.data, img.shape[1], img.shape[0], img.strides[0], QImage.Format_BGR888)
            self.preview.setPixmap(QPixmap.fromImage(qimg))
            parts = [f"{timings.get('fps', 0):.1f} fps", f"latency {timings.get('latency', 0):.0f} ms",
                     f"frame {timings.get('total', 0):.0f} ms", f"x{int(timings.get('workers', 1))} parallel",
                     f"faces {int(timings.get('faces', 0))}"]
            parts += [f"{k} {v:.0f}" for k, v in timings.items()
                      if k in ("detect", "landmarks", "embed", "swap", "blend", "expression", "enhance", "mouth", "network")]
            vc = " | virtual cam ON" if self.engine.vcam.active else ""
            self.stats.setText("   ".join(parts) + vc)
        finally:
            self.engine.preview_busy.clear()

    def _on_status(self, msg: str) -> None:
        self.statusBar().showMessage(msg)

    def _on_error(self, msg: str) -> None:
        self.statusBar().showMessage(msg.splitlines()[0] if msg else "Error")
        QMessageBox.warning(self, "Live FaceSwap", msg)
        if "Virtual camera" in msg:
            self.vcam_chk.blockSignals(True)
            self.vcam_chk.setChecked(False)
            self.vcam_chk.blockSignals(False)
            self.s.virtual_cam = False

    def _on_sources(self, n: int) -> None:
        total = len(self.s.source_images)
        self.source_status.setText(f"{n} of {total} photo(s) contain a usable face." if total else "No source photo yet.")

    def _on_running(self, running: bool) -> None:
        self._running = running
        self.start_btn.setEnabled(True)
        self.start_btn.setText("Stop" if running else "Start")
        self.start_btn.setObjectName("danger" if running else "primary")
        self.start_btn.style().unpolish(self.start_btn)
        self.start_btn.style().polish(self.start_btn)
        if not running:
            self.preview.setText("Stopped")
            self.stats.setText("")

    def closeEvent(self, event) -> None:
        self.s.save()
        self.engine.shutdown()
        super().closeEvent(event)


def main() -> None:
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    app = QApplication(sys.argv)
    app.setApplicationName("Live FaceSwap")
    app.setStyleSheet(STYLE)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())
