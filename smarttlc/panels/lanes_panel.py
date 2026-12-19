"""Phase 3 tab: lines, lanes and densitograms."""
from __future__ import annotations

from typing import TYPE_CHECKING

import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from ..lanes import UNITS, applied_mass, lane_profile, line_y
from .base import StagePanel

if TYPE_CHECKING:
    from ..app import MainWindow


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
        self.table = QtWidgets.QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["Name", "Role", "Amount", "Unit", "µL", "µg", "Plot"])
        self.table.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeToContents)
        self.table.setMinimumHeight(220)
        self.table.itemChanged.connect(self.edited)
        self.table.itemSelectionChanged.connect(self.selection_changed)
        layout.addWidget(self.table)
        form = QtWidgets.QFormLayout()
        self.channel = QtWidgets.QComboBox()
        self.channel.addItems(["green", "gray", "red", "blue"])
        self.baseline = QtWidgets.QCheckBox("Baseline preview")
        form.addRow("Densitogram channel", self.channel)
        form.addRow(QtWidgets.QLabel("Tick Plot in the table to overlay more lanes."))
        form.addRow(self.baseline)
        layout.addLayout(form)
        self.body.insertLayout(1, layout)
        self.channel.currentTextChanged.connect(self.set_channel)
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
        if column == 6:
            lane["plot"] = item.checkState() == QtCore.Qt.Checked
            self.changed()
            return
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
            check = QtWidgets.QTableWidgetItem()
            check.setFlags(QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEnabled)
            check.setCheckState(QtCore.Qt.Checked if lane.get("plot") else QtCore.Qt.Unchecked)
            self.table.setItem(row, 6, check)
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

    def draw_lane(self, row: int, lane: dict, selected: bool):
        """Selected lane: thick outline, tint and handles. Others: a dim outline."""
        colour = "#ffd166" if selected else "#8f7f55"
        outline = self.add_item(pg.PlotCurveItem(
            pen=pg.mkPen(colour, width=3 if selected else 1)))
        label = self.add_item(pg.TextItem(
            lane["name"], color="#ffffff" if selected else colour, anchor=(0.5, 1)))
        fill = top = bottom = centre = side = None
        if selected:
            fill = QtWidgets.QGraphicsPolygonItem()
            fill.setBrush(pg.mkBrush(255, 209, 102, 45))
            fill.setPen(QtGui.QPen(QtCore.Qt.NoPen))
            self.add_item(fill)
            top, bottom, centre, side = (
                self.add_item(pg.TargetItem((0, 0), size=size, symbol=symbol, pen=colour))
                for size, symbol in ((11, "o"), (11, "o"), (13, "crosshair"), (10, "d")))

        def place(item, x, y):
            item.blockSignals(True)
            item.setPos(x, y)
            item.blockSignals(False)

        def redraw():
            (tx, ty), (bx, by), half = lane["top"], lane["bottom"], lane["width"] / 2
            corners = [(tx - half, ty), (tx + half, ty), (bx + half, by), (bx - half, by)]
            ring = corners + corners[:1]
            outline.setData([c[0] for c in ring], [c[1] for c in ring])
            label.setPos(tx, ty)
            if selected:
                fill.setPolygon(QtGui.QPolygonF([QtCore.QPointF(*c) for c in corners]))
                place(top, tx, ty)
                place(bottom, bx, by)
                place(centre, (tx + bx) / 2, (ty + by) / 2)
                place(side, (tx + bx) / 2 + half, (ty + by) / 2)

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

        if selected:
            for item, slot in ((top, move_top), (bottom, move_bottom),
                               (centre, move_lane), (side, resize)):
                item.sigPositionChanged.connect(slot)
        redraw()

    def draw_overlays(self):
        """Lines and lanes on the plate; only the selected lane has handles."""
        for item in self.items:
            self.window.canvas.view.removeItem(item)
        self.items = []
        w, current = self.window, self.table.currentRow()
        badge = w.canvas.lane_badge
        ready = w.color is not None and not w.image_panel.markers
        if ready and 0 <= current < len(self.lanes):
            badge.setText(f"Selected lane: {self.lanes[current]['name']}")
            badge.adjustSize()
            badge.show()
        else:
            badge.hide()
        if not ready:
            return
        if w.project.origin and w.project.front:
            self.draw_line("origin", "#4cc9f0")
            self.draw_line("front", "#f72585")
        for row, lane in enumerate(self.lanes):
            self.draw_lane(row, lane, row == current)

    def selection_changed(self):
        QtCore.QTimer.singleShot(0, self.draw_overlays)
        self.timer.start()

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
        self.draw_overlays()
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
            if not (lane.get("plot") or row == current):
                continue
            result = lane_profile(self.window.color, lane, p.origin, p.front,
                                  p.densito_channel, p.polarity,
                                  self.baseline.isChecked())
            if result:
                chart.plot(*result, name=lane["name"], pen=pg.mkPen(
                    pg.intColor(row, 8), width=3 if row == current else 1))
        chart.enableAutoRange(axis="y")
