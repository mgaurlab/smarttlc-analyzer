"""Phase 4 tab: spot detection, editing and measurement."""
from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets
from rich import box
from rich.markup import escape
from rich.table import Table

from ..config import console
from ..lanes import lane_profile, lane_rgb_rows, line_y
from .base import StagePanel
from ..spots import find_spots, lane_point, smooth, spot_values, walk_bounds

if TYPE_CHECKING:
    from ..app import MainWindow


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
