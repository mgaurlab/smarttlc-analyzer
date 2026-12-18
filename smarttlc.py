#!/usr/bin/env python3
"""SmartTLC Analyzer - open-source TLC plate image analysis (Phase 4: spots).

Usage:  python smarttlc.py [image-or-project]      python smarttlc.py --check
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from dataclasses import asdict, dataclass, field, fields, replace
from importlib import metadata
from pathlib import Path

from rich import box
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.progress import Progress
from rich.table import Table

APP_NAME, VERSION = "SmartTLC Analyzer", "0.4.1"
PROJECT_EXT = ".tlcproj"
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
console = Console()

try:
    import cv2
    import numpy as np
    import pyqtgraph as pg
    from PIL import Image, ImageOps
    from PySide6 import QtCore, QtGui, QtWidgets
except ImportError as exc:
    console.print(Panel(f"Missing dependency: {escape(str(exc))}\n"
                        "Run: pip install -r requirements.txt",
                        border_style="red", box=box.ROUNDED))
    sys.exit(1)


# ====================================================== data model (no Qt)
@dataclass
class Project:
    """Everything needed to reproduce an analysis. Later phases fill the lists."""
    image_path: str = ""
    rotation: int = 0                      # clockwise quarter turns
    crop: list | None = None               # four plate corners
    origin: list | None = None             # [[x1, y1], [x2, y2]]
    front: list | None = None
    densito_channel: str = "green"
    rf_window: list = field(default_factory=lambda: [0.03, 0.97])   # detection window
    spot_sens: int = 6                     # minimum height, multiples of noise
    lanes: list = field(default_factory=list)
    spots: list = field(default_factory=list)   # Phase 4
    channel: str = "color"
    correct: bool = False
    polarity: str = "dark"                 # spots darker or brighter
    bg_scale: int = 20                     # background window, % of short side
    format_version: int = 1

    def save(self, path: Path) -> None:
        data = asdict(self)
        if self.image_path:                # relative, so folders can be moved
            data["image_path"] = os.path.relpath(self.image_path, path.parent)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Project":
        data = json.loads(path.read_text(encoding="utf-8"))
        known = {f.name for f in fields(cls)}
        project = cls(**{k: v for k, v in data.items() if k in known})
        if project.image_path:
            project.image_path = str((path.parent / project.image_path).resolve())
        return project


def read_image(path: str) -> np.ndarray:
    with Image.open(path) as img:
        return np.asarray(ImageOps.exif_transpose(img).convert("RGB"))


# ======================================================= image processing
def order_corners(points) -> np.ndarray:
    """Return corners as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(points, dtype=np.float32)
    rel = pts - pts.mean(axis=0)
    pts = pts[np.argsort(np.arctan2(rel[:, 1], rel[:, 0]))]
    return np.roll(pts, -int(np.argmin(pts.sum(axis=1))), axis=0)


def corners_valid(points) -> bool:
    if len(points) != 4:
        return False
    pts = order_corners(points)
    sides = np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1)
    w, h = int(max(sides[0], sides[2])), int(max(sides[1], sides[3]))
    return min(w, h) >= 20 and bool(cv2.isContourConvex(pts))


def straighten(img: np.ndarray, corners) -> np.ndarray:
    pts = order_corners(corners)
    sides = np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1)
    w, h = int(max(sides[0], sides[2])), int(max(sides[1], sides[3]))
    if not corners_valid(points=corners):
        raise ValueError("Corners must form a convex shape at least 20 px wide.")
    target = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(pts, target), (w, h))


def flatten_light(img: np.ndarray, polarity: str, scale: int,
                  neutral: bool = False) -> np.ndarray:
    """Divide by a background estimated with a window larger than any spot."""
    h, w = img.shape[:2]
    f = min(1.0, 1000 / max(h, w))
    small = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    k = max(3, int(min(small.shape[:2]) * scale / 100)) | 1
    op = cv2.MORPH_CLOSE if polarity == "dark" else cv2.MORPH_OPEN
    bg = cv2.morphologyEx(small, op, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    bg = cv2.resize(cv2.GaussianBlur(bg, (0, 0), k / 3), (w, h)).astype(np.float32)
    # neutral=True (viewing only) maps every channel to one grey level
    target = bg.mean() if neutral else bg.mean(axis=(0, 1))
    gain = target / np.maximum(bg, 1)
    return np.clip(img * gain, 0, 255).astype(np.uint8)


def process(base: np.ndarray, project: Project) -> np.ndarray:
    """Non-destructive pipeline applied to the rotated original."""
    img = straighten(base, project.crop) if project.crop else base
    if project.channel == "gray":
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    elif project.channel != "color":
        img = img[..., ["red", "green", "blue"].index(project.channel)]
    img = np.ascontiguousarray(img)
    if project.correct:
        img = flatten_light(img, project.polarity, project.bg_scale)
    return img


# ====================================================== lanes and profiles
UNITS = ["µg/mL", "mg/mL", "ppm", "µg", "ng"]      # ppm is treated as µg/mL


def line_y(line, x):
    (x1, y1), (x2, y2) = line
    return y1 + (y2 - y1) * (x - x1) / ((x2 - x1) or 1.0)


def applied_mass(lane: dict) -> float | None:
    """Spotted amount in µg, or None if the entries are incomplete."""
    amount, volume, unit = lane.get("amount"), lane.get("volume"), lane.get("unit")
    if amount is None or unit in ("µg", "ng"):
        return amount / 1000 if amount is not None and unit == "ng" else amount
    if volume is None:
        return None
    return amount * volume / (1 if unit == "mg/mL" else 1000)


def lane_rf(lane, origin, front):
    """Rf samples (step 0.001) between the two lane ends, or None if invalid."""
    (tx, ty), (bx, by) = lane["top"], lane["bottom"]

    def rf_of(x, y):
        start = line_y(origin, x)
        return (start - y) / (start - line_y(front, x))

    if line_y(origin, bx) - line_y(front, bx) < 20 or by - ty < 20:
        return None
    low, high = rf_of(bx, by), rf_of(tx, ty)
    return np.arange(low, high, 0.001) if high - low >= 0.02 else None


def lane_grid(lane, origin, front, rf):
    """Pixel coordinates of every (Rf, column) sample of a tilted lane."""
    (tx, ty), (bx, by) = lane["top"], lane["bottom"]
    offsets = np.arange(-lane["width"] / 2, lane["width"] / 2 + 1)
    x = bx + np.tile(offsets, (len(rf), 1))
    for _ in range(3):              # settle x on the tilted axis at each Rf
        start = line_y(origin, x)
        y = start + rf[:, None] * (line_y(front, x) - start)
        x = bx + (tx - bx) * (y - by) / (ty - by) + offsets
    return x.astype(np.float32), y.astype(np.float32)


def lane_profile(img, lane, origin, front, channel, polarity, baseline):
    """Median across a (possibly tilted) lane, only between its two ends."""
    rf = lane_rf(lane, origin, front)
    if rf is None:
        return None
    x, y = lane_grid(lane, origin, front, rf)
    if channel == "gray":
        plane = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    else:
        plane = img[..., ["red", "green", "blue"].index(channel)]
    samples = cv2.remap(plane.astype(np.float32), x, y, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
    signal = np.median(samples, axis=1).astype(np.float32)
    if polarity == "dark":
        signal = 255 - signal
    if baseline:                            # rolling window of 0.2 Rf
        signal = signal - cv2.morphologyEx(
            signal.reshape(-1, 1), cv2.MORPH_OPEN, np.ones((201, 1), np.uint8)).ravel()
    return rf, signal


def lane_rgb_rows(img, lane, origin, front, rf):
    """Mean R, G, B across the lane at every Rf sample (ImageJ-style readout)."""
    x, y = lane_grid(lane, origin, front, rf)
    return np.stack([cv2.remap(img[..., c].astype(np.float32), x, y, cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE).mean(axis=1)
                     for c in range(3)], axis=1)


def smooth(signal):
    return cv2.GaussianBlur(signal.reshape(-1, 1), (0, 0), sigmaX=1, sigmaY=5).ravel()


def walk_bounds(sm, i, rf):
    """Spot edges: walk down from the apex to a minimum or 10 % of its height."""
    floor, low, high = 0.1 * sm[i], i, i
    while low > 0 and sm[low - 1] <= sm[low] and sm[low - 1] > floor:
        low -= 1
    while high < len(sm) - 1 and sm[high + 1] <= sm[high] and sm[high + 1] > floor:
        high += 1
    return float(rf[low]), float(rf[high])


def find_spots(rf, signal, window, k):
    """Peaks inside the Rf window taller than k x noise (and at least 2 units)."""
    sm = smooth(signal)
    inside = (rf >= window[0]) & (rf <= window[1])
    if inside.sum() < 20:
        return []
    noise = 1.4826 * np.median(np.abs(sm[inside] - np.median(sm[inside])))
    limit = max(k * noise, 2.0)
    peaks = [i for i in range(1, len(sm) - 1) if inside[i] and sm[i] >= limit
             and sm[i] >= sm[i - 1] and sm[i] > sm[i + 1]]
    kept = []
    for i in sorted(peaks, key=lambda i: -sm[i]):       # tallest first, 0.03 apart
        if all(abs(rf[i] - rf[j]) >= 0.03 for j in kept):
            kept.append(i)
    return [walk_bounds(sm, i, rf) for i in sorted(kept)]


def spot_values(rf, signal, rows, spot, background):
    """Apex and centroid Rf, height, area, mean RGB and difference from background."""
    mask = (rf >= spot["rf_min"]) & (rf <= spot["rf_max"])
    if mask.sum() < 3:
        return None
    seg, r = np.clip(signal[mask], 0, None), rf[mask]
    rgb = rows[mask].mean(axis=0)
    return {"rf": float(r[np.argmax(seg)]), "height": float(seg.max()),
            "centroid": float((seg * r).sum() / seg.sum()) if seg.sum() else float(r[0]),
            "area": float(np.sum((seg[1:] + seg[:-1]) * np.diff(r)) / 2),
            "rgb": rgb, "delta": rgb - background}


def lane_point(lane, origin, front, rf_value):
    (tx, ty), (bx, by) = lane["top"], lane["bottom"]
    x = (tx + bx) / 2
    for _ in range(3):
        start = line_y(origin, x)
        y = start + rf_value * (line_y(front, x) - start)
        x = bx + (tx - bx) * (y - by) / (ty - by)
    return float(x), float(y)


# ================================================================ widgets
class PlateCanvas(pg.GraphicsLayoutWidget):
    """Zoomable, pannable view of the plate. Overlays are added to `view`."""
    cursorMoved = QtCore.Signal(str)

    def __init__(self):
        super().__init__()
        self.setBackground("#151326")      # dark, like a UV viewing cabinet
        self.setAcceptDrops(False)         # let the main window handle drops
        self.view = self.addViewBox(lockAspect=True, invertY=True)
        self.item = pg.ImageItem(axisOrder="row-major")
        self.view.addItem(self.item)
        self.pixels = None                 # analysis data
        self.transform = None              # display-only adjustment
        self.extra = None                  # extra cursor text
        self.badge = QtWidgets.QLabel(self)
        self.badge.setStyleSheet("background:#ffd166; color:#151326; padding:3px 8px")
        self.badge.move(8, 8)
        self.badge.hide()
        self.scene().sigMouseMoved.connect(self._report)

    def show_image(self, pixels: np.ndarray, auto_range: bool = False) -> None:
        # keep the user's zoom unless asked to fit or the image size changed
        if self.pixels is None or self.pixels.shape[:2] != pixels.shape[:2]:
            auto_range = True
        self.pixels = pixels
        shown = self.transform(pixels) if self.transform else pixels
        self.item.setImage(shown, levels=(0, 255))
        if auto_range:
            self.fit()

    def fit(self):
        """Fit the plate only; overlays never change the zoom."""
        self.view.autoRange(items=[self.item])

    def _report(self, pos) -> None:
        if self.pixels is None:
            return
        p = self.view.mapSceneToView(pos)
        x, y = int(p.x()), int(p.y())
        h, w = self.pixels.shape[:2]
        inside = 0 <= p.x() < w and 0 <= p.y() < h
        rgb = ", ".join(map(str, np.atleast_1d(self.pixels[y, x]))) if inside else ""
        more = self.extra(p.x(), p.y()) if inside and self.extra else ""
        self.cursorMoved.emit(f"x {x}  y {y}  value {rgb}{more}" if inside else "")


class StagePanel(QtWidgets.QWidget):
    """Base class for a workflow stage. Each later phase subclasses this."""

    def __init__(self, description: str, phase: int | None = None):
        super().__init__()
        self.body = QtWidgets.QVBoxLayout(self)
        planned = [f"Planned for Phase {phase}."] if phase else []
        for text in [description] + planned:
            label = QtWidgets.QLabel(text, wordWrap=True)
            self.body.addWidget(label)
        self.body.addStretch()


class ImagePanel(StagePanel):
    """Phase 2 controls: corners, channel and illumination correction."""

    def __init__(self, window: "MainWindow"):
        super().__init__("Select the four plate corners to crop or straighten.")
        self.window = window
        self.markers, self.outline = [], None
        self.timer = QtCore.QTimer(self, singleShot=True, interval=150)
        self.timer.timeout.connect(lambda: window.render(auto_range=False))
        form = QtWidgets.QFormLayout()
        self.select = QtWidgets.QPushButton("Select corners")
        self.apply = QtWidgets.QPushButton("Apply corners", enabled=False)
        clear = QtWidgets.QPushButton("Remove crop")
        self.channel = QtWidgets.QComboBox()
        self.channel.addItems(["color", "gray", "red", "green", "blue"])
        self.correct = QtWidgets.QCheckBox("Correct uneven illumination")
        self.polarity = QtWidgets.QComboBox()
        self.polarity.addItems(["dark", "bright"])
        self.scale = QtWidgets.QSlider(QtCore.Qt.Horizontal, minimum=5, maximum=50)
        self.scale_label = QtWidgets.QLabel("20%")
        scale_row = QtWidgets.QHBoxLayout()
        scale_row.addWidget(self.scale)
        scale_row.addWidget(self.scale_label)
        reset = QtWidgets.QPushButton("Reset adjustments")
        for widget in (self.select, self.apply, clear):
            form.addRow(widget)
        form.addRow("Channel", self.channel)
        form.addRow(self.correct)
        form.addRow("Spots are", self.polarity)
        form.addRow("Background window", scale_row)
        compare = QtWidgets.QPushButton("Hold to compare (no correction)")
        compare.pressed.connect(self.show_uncorrected)
        compare.released.connect(window.render)
        form.addRow(compare)
        form.addRow(reset)
        self.body.insertLayout(1, form)
        self.neutral = QtWidgets.QCheckBox("Neutral background (faint spots)")
        self.invert = QtWidgets.QCheckBox("Invert")
        self.black = QtWidgets.QSlider(QtCore.Qt.Horizontal, maximum=254)
        self.white = QtWidgets.QSlider(QtCore.Qt.Horizontal, minimum=1, maximum=255)
        self.white.setValue(255)
        auto = QtWidgets.QPushButton("Auto contrast")
        plain = QtWidgets.QPushButton("Reset view")
        group = QtWidgets.QGroupBox("View only (data unchanged)")
        view = QtWidgets.QFormLayout(group)
        view.addRow(self.neutral)
        view.addRow(self.invert)
        view.addRow("Black level", self.black)
        view.addRow("White level", self.white)
        view.addRow(auto)
        view.addRow(plain)
        self.body.insertWidget(2, group)
        for signal in (self.neutral.toggled, self.invert.toggled,
                       self.black.valueChanged, self.white.valueChanged):
            signal.connect(self.refresh_view)
        auto.clicked.connect(self.auto_contrast)
        plain.clicked.connect(self.reset_view)
        self.sync()
        self.select.clicked.connect(self.start)
        self.apply.clicked.connect(self.finish)
        clear.clicked.connect(lambda: self.change(crop=None, auto_range=True))
        reset.clicked.connect(lambda: self.change(
            channel="color", correct=False, polarity="dark", bg_scale=20, auto_range=False))
        self.channel.currentTextChanged.connect(lambda v: self.change(channel=v))
        self.correct.toggled.connect(lambda v: self.change(correct=v))
        self.polarity.currentTextChanged.connect(lambda v: self.change(polarity=v))
        self.scale.valueChanged.connect(self._on_scale_changed)

    def neutralised(self, pixels: np.ndarray) -> np.ndarray:
        if not self.neutral.isChecked() or self.markers:
            return pixels
        p = self.window.project
        return flatten_light(pixels, p.polarity, p.bg_scale, neutral=True)

    def view_image(self, pixels: np.ndarray) -> np.ndarray:
        """What the screen shows. Analysis code must use canvas.pixels."""
        low, high = self.black.value(), max(self.white.value(), self.black.value() + 1)
        lut = np.clip((np.arange(256) - low) * 255 / (high - low), 0, 255).astype(np.uint8)
        names = [name for name, active in (
            ("neutral", self.neutral.isChecked()), ("inverted", self.invert.isChecked()),
            ("contrast", (low, high) != (0, 255))) if active]
        badge = self.window.canvas.badge
        badge.setText("View only: " + ", ".join(names))
        badge.adjustSize()
        badge.setVisible(bool(names))
        if self.invert.isChecked():
            lut = 255 - lut
        return cv2.LUT(self.neutralised(pixels), lut)

    def refresh_view(self, *_):
        if self.window.canvas.pixels is not None:
            self.window.canvas.show_image(self.window.canvas.pixels)

    def auto_contrast(self):
        if self.window.canvas.pixels is None:
            return
        shown = self.neutralised(self.window.canvas.pixels)
        low, high = np.percentile(shown, [0.5, 99.5]).astype(int)
        self.black.setValue(int(low))
        self.white.setValue(int(high))

    def reset_view(self):
        self.neutral.setChecked(False)
        self.invert.setChecked(False)
        self.black.setValue(0)
        self.white.setValue(255)

    def show_uncorrected(self):
        if self.window.original is None or self.markers:
            return
        plain = replace(self.window.project, correct=False)
        self.window.canvas.show_image(process(self.window.base(), plain))

    def update_scale_label(self):
        percent = self.window.project.bg_scale
        side = min(self.window.canvas.pixels.shape[:2])
        self.scale_label.setText(f"{percent}% (~{side * percent // 100} px)")

    def _on_scale_changed(self, v: int):
        self.scale_label.setText(f"{v}%")
        self.change(bg_scale=v)

    def sync(self):
        """Show the project's settings without triggering changes."""
        p = self.window.project
        widgets = (self.channel, self.correct, self.polarity, self.scale)
        for widget in widgets:
            widget.blockSignals(True)
        self.channel.setCurrentText(p.channel)
        self.correct.setChecked(p.correct)
        self.polarity.setCurrentText(p.polarity)
        self.scale.setValue(p.bg_scale)
        self.scale_label.setText(f"{p.bg_scale}%")
        for widget in widgets:
            widget.blockSignals(False)

    def change(self, auto_range: bool = False, **settings):
        if self.window.original is None:
            return
        if ("crop" in settings and settings["crop"] != self.window.project.crop
                and not self.window.confirm_clear()):
            return
        self.cancel()
        for name, value in settings.items():
            setattr(self.window.project, name, value)
        self.window.dirty = True
        self.window._refresh()
        self.sync()
        if auto_range:
            self.timer.stop()
            self.window.render(auto_range=True)
        else:
            self.timer.start()

    def start(self):
        if self.window.original is None:
            return
        self.cancel()
        base = self.window.base()
        self.window.canvas.show_image(base, auto_range=True)
        h, w = base.shape[:2]
        corners = self.window.project.crop or [
            [w * .05, h * .05], [w * .95, h * .05],
            [w * .95, h * .95], [w * .05, h * .95]]
        view = self.window.canvas.view
        self.outline = pg.PlotCurveItem(pen=pg.mkPen("#ffd166", width=2))
        view.addItem(self.outline)
        for x, y in corners:
            marker = pg.TargetItem((x, y), size=16, pen="#ffd166")
            view.addItem(marker)
            self.markers.append(marker)
            marker.sigPositionChanged.connect(self.draw)
        self.draw()
        self.refresh_view()
        self.window.lanes_panel.refresh()
        self.apply.setEnabled(True)

    def points(self) -> list:
        return [[m.pos().x(), m.pos().y()] for m in self.markers]

    def draw(self):
        if len(self.markers) == 4:
            pts = order_corners(self.points())
            valid = corners_valid(self.points())
            self.outline.setPen(pg.mkPen("#ffd166" if valid else "#ef476f", width=2))
            self.apply.setEnabled(valid)
            closed = np.vstack([pts, pts[:1]])
            self.outline.setData(closed[:, 0], closed[:, 1])

    def finish(self):
        points = self.points()
        try:
            straighten(self.window.base(), points)
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Check the corners", str(exc))
            return
        self.change(crop=points, auto_range=True)
        console.log("Plate corners applied")

    def cancel(self):
        for item in self.markers + ([self.outline] if self.outline else []):
            self.window.canvas.view.removeItem(item)
        self.markers, self.outline = [], None
        self.apply.setEnabled(False)


class LanesPanel(StagePanel):
    """Phase 3: reference lines, lanes and live densitograms."""

    def __init__(self, window: "MainWindow"):
        super().__init__("Place the origin and front, then add lanes. "
                         "Drag the circles to tilt a lane or set its ends, the cross "
                         "to move it and the diamond to set its width.")
        self.window, self.items = window, []
        self.timer = QtCore.QTimer(self, singleShot=True, interval=60)
        self.timer.timeout.connect(self.plot)
        layout = QtWidgets.QVBoxLayout()
        for row in ((("Place origin and front", self.place_lines),),
                    (("Add lane", self.add), ("Duplicate", self.duplicate),
                     ("Delete", self.delete))):
            buttons = QtWidgets.QHBoxLayout()
            for text, slot in row:
                button = QtWidgets.QPushButton(text)
                button.clicked.connect(lambda _=False, f=slot: f())
                buttons.addWidget(button)
            layout.addLayout(buttons)
        self.table = QtWidgets.QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["Name", "Role", "Amount", "Unit", "µL", "µg"])
        self.table.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeToContents)
        self.table.setMinimumHeight(220)
        self.table.itemChanged.connect(self.edited)
        self.table.itemSelectionChanged.connect(self.timer.start)
        layout.addWidget(self.table)
        form = QtWidgets.QFormLayout()
        self.channel = QtWidgets.QComboBox()
        self.channel.addItems(["green", "gray", "red", "blue"])
        self.overlay = QtWidgets.QCheckBox("Overlay all lanes")
        self.baseline = QtWidgets.QCheckBox("Baseline preview")
        form.addRow("Densitogram channel", self.channel)
        form.addRow(self.overlay)
        form.addRow(self.baseline)
        layout.addLayout(form)
        self.body.insertLayout(1, layout)
        self.channel.currentTextChanged.connect(self.set_channel)
        self.overlay.toggled.connect(self.plot)
        self.baseline.toggled.connect(self.plot)

    @property
    def lanes(self) -> list:
        return self.window.project.lanes

    def changed(self):
        self.window.dirty = True
        self.window._refresh()
        self.timer.start()

    def set_channel(self, name: str):
        self.window.project.densito_channel = name
        self.changed()

    def next_name(self, role: str) -> str:
        prefix, n = ("Std" if role == "control" else "Sample"), 1
        while any(lane["name"] == f"{prefix}-{n}" for lane in self.lanes):
            n += 1
        return f"{prefix}-{n}"

    # ------------------------------------------------------------- actions
    def place_lines(self):
        if self.window.color is None:
            return
        h, w = self.window.color.shape[:2]
        p = self.window.project
        p.origin = [[w * .1, h * .88], [w * .9, h * .88]]
        p.front = [[w * .1, h * .10], [w * .9, h * .10]]
        self.changed()
        self.refresh()

    def ends(self, x: float) -> tuple[list, list]:
        """Default lane ends: just inside the front, just below the origin."""
        h = self.window.color.shape[0]
        p = self.window.project
        if p.origin and p.front:
            start, stop = line_y(p.origin, x), line_y(p.front, x)
            return ([x, start - 0.97 * (start - stop)],
                    [x, start + 0.04 * (start - stop)])
        return [x, h * .08], [x, h * .92]

    def add(self, source: dict | None = None):
        if self.window.color is None:
            return
        w = self.window.color.shape[1]
        width = source["width"] if source else w * .12
        last = self.lanes[-1]["bottom"][0] if self.lanes else None
        x = w * .25 if last is None else min(last + width * 1.4, w - width / 2)
        role = source["role"] if source else ("test" if self.lanes else "control")
        lane = dict(source or {"amount": None, "unit": UNITS[0], "volume": None})
        if source:
            dx = x - source["bottom"][0]
            top, bottom = ([px + dx, py] for px, py in (source["top"], source["bottom"]))
        else:
            top, bottom = self.ends(x)
        lane.update(name=self.next_name(role), role=role, width=width, top=top,
                    bottom=bottom, id=max([l["id"] for l in self.lanes] + [0]) + 1)
        self.lanes.append(lane)
        self.changed()
        self.refresh(select=len(self.lanes) - 1)

    def duplicate(self):
        row = self.table.currentRow()
        if 0 <= row < len(self.lanes):
            self.add(self.lanes[row])

    def delete(self):
        row = self.table.currentRow()
        if 0 <= row < len(self.lanes):
            gone = self.lanes.pop(row)
            self.window.project.spots = [
                s for s in self.window.project.spots if s["lane"] != gone["id"]]
            self.changed()
            self.refresh(select=row - 1)

    # --------------------------------------------------------------- table
    def combo(self, row, column, values, key):
        widget = QtWidgets.QComboBox()
        widget.addItems(values)
        widget.setCurrentText(self.lanes[row][key])
        widget.currentTextChanged.connect(lambda v: self.set_choice(row, key, v))
        self.table.setCellWidget(row, column, widget)

    def set_choice(self, row, key, value):
        lane = self.lanes[row]
        auto = lane["name"].startswith(("Std-", "Sample-"))
        lane[key] = value
        if key == "role" and auto:
            lane["name"] = ""
            lane["name"] = self.next_name(value)
        self.changed()
        QtCore.QTimer.singleShot(0, lambda: self.refresh(select=row))

    def edited(self, item):
        row, column = item.row(), item.column()
        lane, text = self.lanes[row], item.text().strip()
        if column == 0:
            lane["name"] = text or lane["name"]
        else:
            try:
                value = float(text.replace(",", ".")) if text else None
                if value is not None and not 0 <= value < float("inf"):
                    raise ValueError
                lane["amount" if column == 2 else "volume"] = value
            except ValueError:
                self.window.statusBar().showMessage("Enter a positive number.", 5000)
        self.changed()
        QtCore.QTimer.singleShot(0, lambda: self.refresh(select=row))

    def fill_table(self, select):
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.lanes))
        for row, lane in enumerate(self.lanes):
            mass = applied_mass(lane)
            texts = {0: lane["name"], 2: lane["amount"], 4: lane["volume"], 5: mass}
            for column, value in texts.items():
                text = "" if value is None else (
                    value if isinstance(value, str) else f"{value:g}")
                item = QtWidgets.QTableWidgetItem(text)
                if column == 5:
                    item.setFlags(QtCore.Qt.ItemIsEnabled)
                self.table.setItem(row, column, item)
            self.combo(row, 1, ["control", "test"], "role")
            self.combo(row, 3, UNITS, "unit")
        if self.lanes:
            self.table.selectRow(min(max(select, 0), len(self.lanes) - 1))
        self.table.blockSignals(False)

    # ------------------------------------------------------------ overlays
    def add_item(self, item):
        self.window.canvas.view.addItem(item, ignoreBounds=True)
        self.items.append(item)
        return item

    def draw_line(self, key: str, color: str):
        points = getattr(self.window.project, key)
        curve = self.add_item(pg.PlotCurveItem(pen=pg.mkPen(color, width=2)))
        ends = [self.add_item(pg.TargetItem(tuple(pt), size=14, pen=color, label=name))
                for pt, name in zip(points, (key, ""))]

        def update(*_):
            pts = [[e.pos().x(), e.pos().y()] for e in ends]
            curve.setData([p[0] for p in pts], [p[1] for p in pts])
            if pts != getattr(self.window.project, key):
                setattr(self.window.project, key, pts)
                self.changed()

        for end in ends:
            end.sigPositionChanged.connect(update)
        update()

    def draw_lane(self, row: int, lane: dict):
        """Ends tilt and lengthen, centre moves, side diamond sets the width."""
        outline = self.add_item(pg.PlotCurveItem(pen=pg.mkPen("#ffd166", width=1)))
        label = self.add_item(pg.TextItem(lane["name"], color="#ffd166",
                                          anchor=(0.5, 1)))
        top, bottom, centre, side = (
            self.add_item(pg.TargetItem((0, 0), size=size, symbol=symbol,
                                        pen="#ffd166"))
            for size, symbol in ((11, "o"), (11, "o"), (13, "crosshair"), (10, "d")))

        def place(item, x, y):
            item.blockSignals(True)
            item.setPos(x, y)
            item.blockSignals(False)

        def redraw():
            (tx, ty), (bx, by), half = lane["top"], lane["bottom"], lane["width"] / 2
            outline.setData([tx - half, tx + half, bx + half, bx - half, tx - half],
                            [ty, ty, by, by, ty])
            place(top, tx, ty)
            place(bottom, bx, by)
            place(centre, (tx + bx) / 2, (ty + by) / 2)
            place(side, (tx + bx) / 2 + half, (ty + by) / 2)
            label.setPos(tx, ty)

        def apply(**values):
            lane.update(values)
            redraw()
            self.changed()

        def move_top(*_):
            apply(top=[top.pos().x(), min(top.pos().y(), lane["bottom"][1] - 25)])

        def move_bottom(*_):
            apply(bottom=[bottom.pos().x(), max(bottom.pos().y(), lane["top"][1] + 25)])

        def move_lane(*_):
            (tx, ty), (bx, by) = lane["top"], lane["bottom"]
            dx = centre.pos().x() - (tx + bx) / 2
            dy = centre.pos().y() - (ty + by) / 2
            apply(top=[tx + dx, ty + dy], bottom=[bx + dx, by + dy])

        def resize(*_):
            middle = (lane["top"][0] + lane["bottom"][0]) / 2
            apply(width=max(2 * abs(side.pos().x() - middle), 6))

        for item, slot in ((top, move_top), (bottom, move_bottom),
                           (centre, move_lane), (side, resize)):
            item.sigPositionChanged.connect(slot)
            item.sigPositionChangeFinished.connect(
                lambda *_: self.table.selectRow(row))
        redraw()

    def refresh(self, select: int | None = None):
        """Rebuild overlays and table from the project."""
        for item in self.items:
            self.window.canvas.view.removeItem(item)
        self.items = []
        for lane in self.lanes:
            lane.setdefault("id", max([l.get("id", 0) for l in self.lanes]) + 1)
        for lane in self.lanes:            # upgrade lanes saved by 0.3.0
            if "bottom" not in lane and self.window.color is not None:
                lane["top"], lane["bottom"] = self.ends(lane.pop("x"))
        self.channel.blockSignals(True)
        self.channel.setCurrentText(self.window.project.densito_channel)
        self.channel.blockSignals(False)
        self.fill_table(self.table.currentRow() if select is None else select)
        if self.window.color is not None and not self.window.image_panel.markers:
            if self.window.project.origin and self.window.project.front:
                self.draw_line("origin", "#4cc9f0")
                self.draw_line("front", "#f72585")
            for row, lane in enumerate(self.lanes):
                self.draw_lane(row, lane)
        self.plot()

    def plot(self, *_):
        self._plot()
        panel = getattr(self.window, "spots_panel", None)
        if panel:
            panel.refresh()

    def _plot(self):
        chart, p = self.window.profile, self.window.project
        chart.clear()
        if self.window.color is None or not (p.origin and p.front):
            return
        current = self.table.currentRow()
        for row, lane in enumerate(self.lanes):
            if not (self.overlay.isChecked() or row == current):
                continue
            result = lane_profile(self.window.color, lane, p.origin, p.front,
                                  p.densito_channel, p.polarity,
                                  self.baseline.isChecked())
            if result:
                chart.plot(*result, pen=pg.intColor(row, 8), name=lane["name"])
        chart.enableAutoRange(axis="y")


class SpotsPanel(StagePanel):
    """Phase 4: detect, edit and measure spots."""
    COLUMNS = ["Lane", "Rf", "Centroid", "Height", "Area", "RGB", "ΔRGB"]

    def __init__(self, window: "MainWindow"):
        super().__init__("Detect spots, then drag the blue bounds on the densitogram "
                         "to adjust them. Area is measured between the bounds.")
        self.window, self.items, self.cache, self.rows = window, [], {}, []
        self.selected = None
        self.band = pg.LinearRegionItem(values=(0.03, 0.97),
                                        brush=pg.mkBrush(255, 255, 255, 14),
                                        pen=pg.mkPen("#999999"))
        self.band.sigRegionChanged.connect(self.band_moved)
        self.low = QtWidgets.QDoubleSpinBox(decimals=2, singleStep=0.01,
                                            minimum=-0.05, maximum=1.05)
        self.high = QtWidgets.QDoubleSpinBox(decimals=2, singleStep=0.01,
                                             minimum=-0.05, maximum=1.05)
        self.sens = QtWidgets.QSlider(QtCore.Qt.Horizontal, minimum=3, maximum=20)
        self.sens_label = QtWidgets.QLabel()
        self.lane_box = QtWidgets.QComboBox()
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.sens)
        row.addWidget(self.sens_label)
        form = QtWidgets.QFormLayout()
        form.addRow("Selected lane", self.lane_box)
        form.addRow("Rf window from", self.low)
        form.addRow("to", self.high)
        form.addRow("Minimum height", row)
        layout = QtWidgets.QVBoxLayout()
        layout.addLayout(form)
        for line in ((("Detect (selected lane)", lambda: self.detect(False)),
                      ("Detect (all)", lambda: self.detect(True))),
                     (("Add spot", None), ("Delete", self.delete),
                      ("Clear lane", self.clear_lane))):
            buttons = QtWidgets.QHBoxLayout()
            for text, slot in line:
                button = QtWidgets.QPushButton(text)
                if slot:
                    button.clicked.connect(lambda _=False, f=slot: f())
                else:                      # click on the densitogram to add
                    button.setCheckable(True)
                    self.add_btn = button
                buttons.addWidget(button)
            layout.addLayout(buttons)
        self.add_btn.setStyleSheet(
            "QPushButton:checked { background:#ffd166; color:#151326; }")
        self.add_btn.toggled.connect(self.mode_changed)
        self.lane_box.currentIndexChanged.connect(self.lane_chosen)
        window.canvas.scene().sigMouseClicked.connect(self.plate_clicked)
        self.table = QtWidgets.QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeToContents)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setMinimumHeight(220)
        self.table.itemSelectionChanged.connect(self.picked)
        layout.addWidget(self.table)
        self.body.insertLayout(1, layout)
        for spin in (self.low, self.high):
            spin.valueChanged.connect(self.window_edited)
        self.sens.valueChanged.connect(self.sens_edited)

    # ------------------------------------------------------------ helpers
    @property
    def project(self):
        return self.window.project

    def active(self):
        row = self.window.lanes_panel.table.currentRow()
        return self.project.lanes[row] if 0 <= row < len(self.project.lanes) else None

    def lane_data(self, lane):
        p, w = self.project, self.window
        result = lane_profile(w.color, lane, p.origin, p.front,
                              p.densito_channel, p.polarity, True)
        if result is None:
            return None
        rows = lane_rgb_rows(w.color, lane, p.origin, p.front, result[0])
        self.cache[lane["id"]] = (result[0], result[1], rows)
        return self.cache[lane["id"]]

    def changed(self):
        self.window.dirty = True
        self.window._refresh()

    def sync(self):
        p = self.project
        current = self.window.lanes_panel.table.currentRow()
        self.lane_box.blockSignals(True)
        self.lane_box.clear()
        self.lane_box.addItems([lane["name"] for lane in p.lanes])
        if 0 <= current < len(p.lanes):
            self.lane_box.setCurrentIndex(current)
        self.lane_box.blockSignals(False)
        for widget, value in ((self.low, p.rf_window[0]), (self.high, p.rf_window[1]),
                              (self.sens, p.spot_sens)):
            widget.blockSignals(True)
            widget.setValue(value)
            widget.blockSignals(False)
        self.sens_label.setText(f"{p.spot_sens} x noise")

    # ------------------------------------------------------------ settings
    def window_edited(self, *_):
        self.project.rf_window = [self.low.value(), self.high.value()]
        self.band.blockSignals(True)
        self.band.setRegion(self.project.rf_window)
        self.band.blockSignals(False)
        self.changed()

    def band_moved(self):
        low, high = self.band.getRegion()
        self.project.rf_window = [round(low, 3), round(high, 3)]
        self.sync()
        self.changed()

    def sens_edited(self, value):
        self.project.spot_sens = value
        self.sens_label.setText(f"{value} x noise")
        self.changed()

    # ------------------------------------------------------------- actions
    def detect(self, every: bool):
        p, lanes = self.project, self.project.lanes
        if self.window.color is None or not (p.origin and p.front) or not lanes:
            return
        targets = lanes if every else [self.active()]
        table = Table(title="Detected spots", box=box.ROUNDED)
        for column in ("Lane", "Rf bounds"):
            table.add_column(column)
        for lane in filter(None, targets):
            data = self.lane_data(lane)
            if data is None:
                continue
            found = find_spots(data[0], data[1], p.rf_window, p.spot_sens)
            p.spots = [s for s in p.spots if not (
                s["lane"] == lane["id"] and s["source"] == "auto")]
            p.spots += [{"lane": lane["id"], "rf_min": lo, "rf_max": hi,
                         "source": "auto"} for lo, hi in found]
            table.add_row(escape(lane["name"]),
                          ", ".join(f"{lo:.2f}-{hi:.2f}" for lo, hi in found) or "none")
        console.print(table)
        self.window.statusBar().showMessage(
            f"Detected {sum(1 for _ in table.rows)} lane(s) with the current settings.", 6000)
        self.changed()
        self.refresh()

    def delete(self):
        if self.selected is not None:
            self.project.spots = [s for s in self.project.spots if s is not self.selected]
            self.selected = None
            self.changed()
            self.refresh()

    def clear_lane(self):
        lane = self.active()
        if lane:
            self.project.spots = [s for s in self.project.spots if s["lane"] != lane["id"]]
            self.changed()
            self.refresh()

    def lane_chosen(self, index: int):
        table = self.window.lanes_panel.table
        if 0 <= index < table.rowCount() and index != table.currentRow():
            table.selectRow(index)

    def mode_changed(self, on: bool):
        bar = self.window.statusBar()
        if on:
            bar.showMessage("Add mode: click the spot on the plate or on the "
                            "densitogram. Click Add spot again to stop.")
        else:
            bar.clearMessage()

    def add_at(self, lane: dict, rf_click: float):
        """Add a spot at the strongest point within 0.03 Rf of the click."""
        data = self.lane_data(lane)
        near = np.where(np.abs(data[0] - rf_click) <= 0.03)[0] if data else []
        if len(near) < 3:
            self.window.statusBar().showMessage("No signal there; click inside the lane.", 5000)
            return
        sm = smooth(data[1])
        apex = near[np.argmax(sm[near])]
        low, high = walk_bounds(sm, apex, data[0])
        low, high = min(low, data[0][apex] - 0.015), max(high, data[0][apex] + 0.015)
        self.project.spots.append({"lane": lane["id"], "rf_min": low, "rf_max": high,
                                   "source": "manual"})
        self.window.statusBar().showMessage(
            f"Added spot at Rf {data[0][apex]:.2f} in {lane['name']}", 6000)
        self.changed()
        self.refresh()

    def chart_clicked(self, event):
        chart, lane = self.window.profile.plotItem.vb, self.active()
        if (self.add_btn.isChecked() and lane is not None
                and event.button() == QtCore.Qt.LeftButton
                and chart.sceneBoundingRect().contains(event.scenePos())):
            self.add_at(lane, chart.mapSceneToView(event.scenePos()).x())

    def plate_clicked(self, event):
        """Click a lane on the plate to select it, or to add a spot in add mode."""
        w, p = self.window, self.project
        if (event.button() != QtCore.Qt.LeftButton or w.color is None
                or w.image_panel.markers
                or not w.canvas.view.sceneBoundingRect().contains(event.scenePos())):
            return
        point = w.canvas.view.mapSceneToView(event.scenePos())
        x, y = point.x(), point.y()
        for row, lane in enumerate(p.lanes):
            (tx, ty), (bx, by), half = lane["top"], lane["bottom"], lane["width"] / 2
            quad = np.float32([[tx - half, ty], [tx + half, ty],
                               [bx + half, by], [bx - half, by]])
            if cv2.pointPolygonTest(quad, (float(x), float(y)), False) >= 0:
                w.lanes_panel.table.selectRow(row)
                if self.add_btn.isChecked() and p.origin and p.front:
                    start = line_y(p.origin, x)
                    self.add_at(lane, (start - y) / (start - line_y(p.front, x)))
                return

    # -------------------------------------------------------------- display
    def measure(self):
        """Recompute every spot from its bounds (values are never stored)."""
        self.rows = []
        for k, lane in enumerate(self.project.lanes):
            mine = [s for s in self.project.spots if s["lane"] == lane["id"]]
            data = (self.cache.get(lane["id"]) or self.lane_data(lane)) if mine else None
            if data is None:
                continue
            rf, signal, rgb = data
            outside = (rf >= self.project.rf_window[0]) & (rf <= self.project.rf_window[1])
            for spot in mine:
                outside &= ~((rf >= spot["rf_min"]) & (rf <= spot["rf_max"]))
            background = np.median(rgb[outside], axis=0) if outside.sum() > 10 \
                else rgb.mean(axis=0)
            for spot in sorted(mine, key=lambda s: s["rf_min"]):
                values = spot_values(rf, signal, rgb, spot, background)
                if values:
                    self.rows.append({"lane": lane, "spot": spot, "values": values})

    def refresh(self):
        w, p = self.window, self.project
        for container, item in self.items:
            container.removeItem(item)
        self.items, self.cache, self.rows = [], {}, []
        self.sync()
        ready = w.color is not None and p.origin and p.front and not w.image_panel.markers
        if ready:
            self.measure()
            self.draw(w, p)
        self.fill()

    def draw(self, w, p):
        chart, view = w.profile, w.canvas.view
        self.band.blockSignals(True)
        self.band.setRegion(p.rf_window)
        self.band.blockSignals(False)
        chart.addItem(self.band, ignoreBounds=True)
        self.items.append((chart, self.band))
        active = self.active()
        points = [lane_point(r["lane"], p.origin, p.front, r["values"]["rf"])
                  for r in self.rows]
        ring = pg.ScatterPlotItem(pos=points, symbol="o", size=18, brush=None,
                                  pen=pg.mkPen("#80ed99", width=2))
        view.addItem(ring, ignoreBounds=True)
        self.items.append((view, ring))
        for (x, y), r in zip(points, self.rows):
            label = pg.TextItem(f"{r['values']['rf']:.2f}", color="#80ed99",
                                anchor=(0, 0.5))
            label.setPos(x + r["lane"]["width"] / 2, y)
            view.addItem(label, ignoreBounds=True)
            self.items.append((view, label))
            if r["lane"] is active:
                region = pg.LinearRegionItem(
                    (r["spot"]["rf_min"], r["spot"]["rf_max"]),
                    brush=pg.mkBrush(76, 201, 240, 45), pen=pg.mkPen("#4cc9f0"))
                region.sigRegionChanged.connect(
                    lambda *_, rg=region, sp=r["spot"]: self.bounds_moved(rg, sp))
                region.sigRegionChangeFinished.connect(
                    lambda *_: QtCore.QTimer.singleShot(0, self.refresh))
                chart.addItem(region, ignoreBounds=True)
                self.items.append((chart, region))

    def bounds_moved(self, region, spot):
        spot["rf_min"], spot["rf_max"] = region.getRegion()
        self.measure()
        self.fill()
        self.changed()

    def fill(self):
        table = self.table
        table.blockSignals(True)
        table.setRowCount(len(self.rows))
        for i, row in enumerate(self.rows):
            v = row["values"]
            cells = [row["lane"]["name"], f"{v['rf']:.3f}", f"{v['centroid']:.3f}",
                     f"{v['height']:.1f}", f"{v['area']:.2f}",
                     "/".join(f"{c:.0f}" for c in v["rgb"]),
                     "/".join(f"{c:+.0f}" for c in v["delta"])]
            for column, text in enumerate(cells):
                item = QtWidgets.QTableWidgetItem(text)
                item.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
                table.setItem(i, column, item)
            if row["spot"] is self.selected:
                table.selectRow(i)
        table.blockSignals(False)

    def picked(self):
        i = self.table.currentRow()
        if not 0 <= i < len(self.rows):
            self.selected = None
            return
        self.selected = self.rows[i]["spot"]
        k = self.project.lanes.index(self.rows[i]["lane"])
        if k != self.window.lanes_panel.table.currentRow():
            self.window.lanes_panel.table.selectRow(k)


STAGES = [
    ("Results", "Rf values, calibration and concentrations.", 5),
    ("Report", "Export tables and a PDF report.", 6),
]


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.project, self.project_file, self.dirty = Project(), None, False
        self.original = None               # untouched pixels
        self.color = None                  # corrected colour data for profiles
        self.resize(1200, 800)
        self.setAcceptDrops(True)

        self.canvas = PlateCanvas()
        self.setCentralWidget(self.canvas)

        tabs = QtWidgets.QTabWidget()
        self.image_panel = ImagePanel(self)
        scroll = QtWidgets.QScrollArea(widgetResizable=True)
        scroll.setWidget(self.image_panel)
        tabs.addTab(scroll, "Image")
        self.canvas.transform = self.image_panel.view_image
        self.lanes_panel = LanesPanel(self)
        lanes_scroll = QtWidgets.QScrollArea(widgetResizable=True)
        lanes_scroll.setWidget(self.lanes_panel)
        tabs.addTab(lanes_scroll, "Lanes")
        self.spots_panel = SpotsPanel(self)
        spots_scroll = QtWidgets.QScrollArea(widgetResizable=True)
        spots_scroll.setWidget(self.spots_panel)
        tabs.addTab(spots_scroll, "Spots")
        for title, description, phase in STAGES:
            tabs.addTab(StagePanel(description, phase), title)
        side = self._dock("Workflow", tabs, QtCore.Qt.RightDockWidgetArea)
        self.setCorner(QtCore.Qt.BottomRightCorner, QtCore.Qt.RightDockWidgetArea)

        self.profile = pg.PlotWidget()     # densitogram, used from Phase 3
        self.profile.setLabel("bottom", "Rf")
        self.profile.setLabel("left", "Signal")
        self.profile.setXRange(-0.05, 1.05)
        self.profile.addLegend()
        self.profile.scene().sigMouseClicked.connect(self.spots_panel.chart_clicked)
        plot = self._dock("Densitogram", self.profile,
                          QtCore.Qt.BottomDockWidgetArea)
        self.resizeDocks([side], [480], QtCore.Qt.Horizontal)
        self.resizeDocks([plot], [220], QtCore.Qt.Vertical)

        self.cursor_label = QtWidgets.QLabel()
        self.statusBar().addPermanentWidget(self.cursor_label)
        self.canvas.cursorMoved.connect(self.cursor_label.setText)
        self.canvas.extra = self.rf_text
        self.profile.plotItem.layout.setContentsMargins(4, 12, 12, 4)
        self.statusBar().setMinimumHeight(28)
        self._build_menus()
        self._refresh()
        self.statusBar().showMessage("Open or drop a plate image to begin.")

    def _dock(self, title, widget, area):
        dock = QtWidgets.QDockWidget(title, self)
        dock.setObjectName(title)
        dock.setWidget(widget)
        self.addDockWidget(area, dock)
        return dock

    def _build_menus(self):
        keys = QtGui.QKeySequence
        menus = {
            "&File": [("Open…", keys.Open, self.open_dialog),
                      ("Save project", keys.Save, self.save),
                      ("Save project as…", keys.SaveAs, lambda: self.save(True)),
                      ("Quit", keys.Quit, self.close)],
            "&Image": [("Rotate left", "Ctrl+L", lambda: self.rotate(-1)),
                       ("Rotate right", "Ctrl+R", lambda: self.rotate(1))],
            "&View": [("Fit to window", "Ctrl+0", self.canvas.fit)],
            "&Help": [("About", None, self.about)],
        }
        toolbar = self.addToolBar("Main")
        toolbar.setObjectName("Main")
        for menu_name, entries in menus.items():
            menu = self.menuBar().addMenu(menu_name)
            for text, shortcut, slot in entries:
                action = menu.addAction(text)
                if shortcut is not None:
                    action.setShortcut(shortcut)
                action.triggered.connect(lambda _=False, f=slot: f())
                if menu_name in ("&File", "&Image") and text in (
                        "Open…", "Save project", "Rotate left", "Rotate right"):
                    toolbar.addAction(action)

    # ---------------------------------------------------------- file actions
    def open_dialog(self):
        patterns = " ".join(f"*{e}" for e in IMAGE_EXTS + (PROJECT_EXT,))
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open", "", f"Plates and projects ({patterns});;All files (*)")
        if path:
            self.open_path(path)

    def open_path(self, path: str):
        if not self.confirm_discard():
            return
        try:
            source = Path(path).resolve()
            is_project = source.suffix.lower() == PROJECT_EXT
            project = Project.load(source) if is_project else Project(str(source))
            original = read_image(project.image_path)
            pixels = process(np.ascontiguousarray(
                np.rot90(original, -project.rotation)), project)
        except Exception as exc:           # show any load failure to the user
            console.log(f"[red]Could not open:[/red] {escape(str(exc))}")
            QtWidgets.QMessageBox.warning(self, "Could not open file", str(exc))
            return
        self.image_panel.cancel()
        self.canvas.pixels = None
        self.image_panel.reset_view()
        self.original = original
        self.project, self.dirty = project, False
        self.image_panel.sync()
        self.project_file = source if is_project else None
        self.canvas.show_image(pixels, auto_range=True)
        self.update_color()
        self.lanes_panel.refresh(select=0)
        self.image_panel.update_scale_label()
        self._refresh()
        self.statusBar().clearMessage()
        console.log(f"Opened [cyan]{escape(source.name)}[/cyan] "
                    f"({pixels.shape[1]} x {pixels.shape[0]} px)")

    def save(self, ask: bool = False) -> bool:
        if not self.project.image_path:
            return False
        target = self.project_file
        if ask or target is None:
            suggestion = str(Path(self.project.image_path).with_suffix(PROJECT_EXT))
            name, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, "Save project", suggestion, f"Project (*{PROJECT_EXT})")
            if not name:
                return False
            target = Path(name).with_suffix(PROJECT_EXT)
        try:
            self.project.save(target)
        except OSError as exc:
            QtWidgets.QMessageBox.warning(self, "Could not save", str(exc))
            return False
        self.project_file, self.dirty = target, False
        self._refresh()
        console.log(f"Saved [green]{escape(target.name)}[/green]")
        if self.project.lanes:
            table = Table(title="Lanes", box=box.ROUNDED)
            for column in ("Name", "Role", "Applied µg"):
                table.add_column(column)
            for lane in self.project.lanes:
                mass = applied_mass(lane)
                table.add_row(escape(lane["name"]), lane["role"],
                              "-" if mass is None else f"{mass:g}")
            console.print(table)
        return True

    def update_color(self):
        self.color = process(self.base(), replace(self.project, channel="color"))

    def rf_text(self, x: float, y: float) -> str:
        p = self.project
        if not (p.origin and p.front) or self.image_panel.markers:
            return ""
        start, stop = line_y(p.origin, x), line_y(p.front, x)
        return f"  Rf {(start - y) / (start - stop):.2f}" if start - stop > 1 else ""

    def confirm_clear(self) -> bool:
        """Geometry changes would misalign lines and lanes."""
        p = self.project
        if not (p.lanes or p.origin):
            return True
        box_ = QtWidgets.QMessageBox
        if box_.question(self, "Clear lines and lanes?",
                         "Cropping or rotating removes the lines and lanes.") != box_.Yes:
            return False
        p.lanes, p.spots, p.origin, p.front = [], [], None, None
        return True

    def base(self) -> np.ndarray:
        return np.ascontiguousarray(np.rot90(self.original, -self.project.rotation))

    def render(self, auto_range: bool = False):
        try:
            self.canvas.show_image(process(self.base(), self.project), auto_range=auto_range)
            self.image_panel.update_scale_label()
            self.update_color()
            self.lanes_panel.refresh()
        except (ValueError, cv2.error) as exc:
            console.log(f"[red]Processing failed:[/red] {escape(str(exc))}")
            self.statusBar().showMessage(str(exc), 8000)

    def rotate(self, turns: int):
        if self.original is None or not self.confirm_clear():
            return
        self.image_panel.cancel()
        for _ in range(turns % 4):         # move saved corners with the image
            if self.project.crop:
                height = self.base().shape[0]
                self.project.crop = [[height - y, x] for x, y in self.project.crop]
            self.project.rotation = (self.project.rotation + 1) % 4
        self.render(auto_range=True)
        self.dirty = True
        self._refresh()

    def confirm_discard(self) -> bool:
        if not self.dirty:
            return True
        box_ = QtWidgets.QMessageBox
        answer = box_.question(self, "Unsaved changes", "Save changes first?",
                               box_.Save | box_.Discard | box_.Cancel)
        if answer == box_.Save:
            return self.save()
        return answer == box_.Discard

    def about(self):
        QtWidgets.QMessageBox.about(
            self, "About", f"{APP_NAME} {VERSION}\nOpen-source TLC analysis.")

    def _refresh(self):
        source = self.project_file or self.project.image_path
        name = f"{Path(source).name} - " if source else ""
        self.setWindowTitle(f"{'* ' if self.dirty else ''}{name}{APP_NAME}")

    # ----------------------------------------------------------- Qt events
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        path = event.mimeData().urls()[0].toLocalFile()
        if path:
            self.open_path(path)

    def closeEvent(self, event):
        event.accept() if self.confirm_discard() else event.ignore()


# ================================================================== entry
def environment_table() -> Table:
    table = Table(title=f"{APP_NAME} {VERSION}", box=box.ROUNDED)
    table.add_column("Component")
    table.add_column("Version")
    table.add_row("Python", platform.python_version())
    with Progress(console=console, transient=True) as progress:
        names = ["PySide6", "pyqtgraph", "numpy", "Pillow", "opencv-python-headless", "rich"]
        for name in progress.track(names, description="Checking"):
            table.add_row(name, metadata.version(name))
    return table


def main() -> int:
    parser = argparse.ArgumentParser(description=APP_NAME)
    parser.add_argument("file", nargs="?", help="plate image or .tlcproj")
    parser.add_argument("--check", action="store_true",
                        help="print versions and exit")
    args = parser.parse_args()
    console.print(environment_table())
    if args.check:
        return 0
    app = QtWidgets.QApplication(sys.argv[:1])
    app.setApplicationName(APP_NAME)
    window = MainWindow()
    window.show()
    if args.file:
        window.open_path(args.file)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
