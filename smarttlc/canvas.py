"""Zoomable plate view."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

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
        self.lane_badge = QtWidgets.QLabel(self)
        self.lane_badge.setStyleSheet(
            "background:#151326; color:#ffffff; border:1px solid #ffd166; padding:3px 8px")
        self.lane_badge.move(8, 44)
        self.lane_badge.hide()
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
