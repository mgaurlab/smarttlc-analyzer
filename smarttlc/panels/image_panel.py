"""Phase 2 tab: corners, channel, correction and view-only controls."""
from __future__ import annotations

from typing import TYPE_CHECKING

from dataclasses import replace

import cv2
import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..config import console
from ..imaging import corners_valid, flatten_light, order_corners, process, straighten
from .base import StagePanel

if TYPE_CHECKING:
    from ..app import MainWindow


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
        self.gamma_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal, minimum=20, maximum=300)
        self.gamma_slider.setValue(100)
        self.gamma_label = QtWidgets.QLabel("1.00")
        gamma_row = QtWidgets.QHBoxLayout()
        gamma_row.addWidget(self.gamma_slider)
        gamma_row.addWidget(self.gamma_label)
        self.colormap_box = QtWidgets.QComboBox()
        self.colormap_box.addItems(["none", "inferno", "viridis", "plasma", "magma", "jet"])
        auto = QtWidgets.QPushButton("Auto contrast")
        plain = QtWidgets.QPushButton("Reset view")
        group = QtWidgets.QGroupBox("View only (data unchanged)")
        view = QtWidgets.QFormLayout(group)
        view.addRow(self.neutral)
        view.addRow(self.invert)
        view.addRow("Black level", self.black)
        view.addRow("White level", self.white)
        view.addRow("Gamma", gamma_row)
        view.addRow("Heat map", self.colormap_box)
        view.addRow(auto)
        view.addRow(plain)
        self.body.insertWidget(2, group)
        for signal in (self.neutral.toggled, self.invert.toggled,
                       self.black.valueChanged, self.white.valueChanged,
                       self.gamma_slider.valueChanged, self.colormap_box.currentTextChanged):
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
        gamma = max(self.gamma_slider.value() / 100.0, 0.05)
        self.gamma_label.setText(f"{gamma:.2f}")
        cmap_name = self.colormap_box.currentText()
        norm = np.clip((np.arange(256) - low) / (high - low), 0.0, 1.0)
        if abs(gamma - 1.0) > 1e-3:
            norm = np.power(norm, 1.0 / gamma)
        lut = np.clip(norm * 255.0, 0, 255).astype(np.uint8)
        names = [name for name, active in (
            ("neutral", self.neutral.isChecked()), ("inverted", self.invert.isChecked()),
            ("contrast", (low, high) != (0, 255)),
            (f"gamma {gamma:.2f}", abs(gamma - 1.0) > 1e-3),
            (cmap_name, cmap_name != "none")) if active]
        badge = self.window.canvas.badge
        badge.setText("View only: " + ", ".join(names))
        badge.adjustSize()
        badge.setVisible(bool(names))
        if self.invert.isChecked():
            lut = 255 - lut
        out = cv2.LUT(self.neutralised(pixels), lut)
        cmaps = {
            "inferno": cv2.COLORMAP_INFERNO,
            "viridis": cv2.COLORMAP_VIRIDIS,
            "plasma": cv2.COLORMAP_PLASMA,
            "magma": cv2.COLORMAP_MAGMA,
            "jet": cv2.COLORMAP_JET,
        }
        if cmap_name in cmaps:
            gray = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY) if out.ndim == 3 else out
            out = cv2.cvtColor(cv2.applyColorMap(gray, cmaps[cmap_name]), cv2.COLOR_BGR2RGB)
        return out

    def refresh_view(self, *_):
        p = self.window.project
        p.view_gamma = round(self.gamma_slider.value() / 100.0, 2)
        p.view_colormap = self.colormap_box.currentText()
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
        self.gamma_slider.setValue(100)
        self.colormap_box.setCurrentText("none")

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
        widgets = (self.channel, self.correct, self.polarity, self.scale,
                   self.gamma_slider, self.colormap_box)
        for widget in widgets:
            widget.blockSignals(True)
        self.channel.setCurrentText(p.channel)
        self.correct.setChecked(p.correct)
        self.polarity.setCurrentText(p.polarity)
        self.scale.setValue(p.bg_scale)
        self.scale_label.setText(f"{p.bg_scale}%")
        gamma_val = int(round(max(0.2, min(3.0, float(p.view_gamma))) * 100))
        self.gamma_slider.setValue(gamma_val)
        self.gamma_label.setText(f"{gamma_val / 100.0:.2f}")
        if p.view_colormap in ("none", "inferno", "viridis", "plasma", "magma", "jet"):
            self.colormap_box.setCurrentText(p.view_colormap)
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
