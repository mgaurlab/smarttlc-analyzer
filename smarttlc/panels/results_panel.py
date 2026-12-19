"""Phase 5 tab: quantification, % area, normalisation, and calibration curves."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..quant import quantify_project
from .base import StagePanel


class ResultsPanel(StagePanel):
    """Phase 5: Rf metrics, % area, normalisation, calibration & estimates."""
    COLUMNS = [
        "Lane", "Name", "Role", "Rf", "Area", "% Area", "Norm %",
        "Height", "Est. µg", "Est. mg/mL", "Flag",
    ]

    def __init__(self, window):
        super().__init__(
            "Calculate peak area/height, % area, fraction normalisation, "
            "fit control standards (linear / through origin / quadratic), and estimate test amounts."
        )
        self.window = window
        self._last_rows: list[dict] = []

        controls = QtWidgets.QFormLayout()
        self.metric_box = QtWidgets.QComboBox()
        self.metric_box.addItems(["area", "height"])
        self.model_box = QtWidgets.QComboBox()
        self.model_box.addItems(["linear", "linear_zero", "quadratic"])
        self.rf_tol = QtWidgets.QDoubleSpinBox()
        self.rf_tol.setRange(0.005, 0.20)
        self.rf_tol.setSingleStep(0.005)
        self.rf_tol.setDecimals(3)
        self.rf_tol.setValue(0.040)
        self.exclude_origin = QtWidgets.QCheckBox("Exclude origin zone (Rf < 0.05) from calibration")
        self.exclude_origin.setChecked(True)

        controls.addRow("Metric", self.metric_box)
        controls.addRow("Calibration model", self.model_box)
        controls.addRow("Std Rf tolerance", self.rf_tol)
        controls.addRow(self.exclude_origin)

        btn_row = QtWidgets.QHBoxLayout()
        self.calc_btn = QtWidgets.QPushButton("Calculate results")
        self.ref_btn = QtWidgets.QPushButton("Set ref spot")
        self.clear_ref_btn = QtWidgets.QPushButton("Clear ref")
        self.copy_btn = QtWidgets.QPushButton("Copy table (TSV)")
        for b in (self.calc_btn, self.ref_btn, self.clear_ref_btn, self.copy_btn):
            btn_row.addWidget(b)

        self.summary = QtWidgets.QLabel("Calibration: —")
        self.summary.setWordWrap(True)

        self.plot = pg.PlotWidget()
        self.plot.setMinimumHeight(180)
        self.plot.setLabel("bottom", "Applied Standard (µg)")
        self.plot.setLabel("left", "Peak Area")

        self.table = QtWidgets.QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setMinimumHeight(210)

        self.body.insertLayout(1, controls)
        self.body.insertLayout(2, btn_row)
        self.body.insertWidget(3, self.summary)
        self.body.insertWidget(4, self.plot)
        self.body.insertWidget(5, self.table)

        self.calc_btn.clicked.connect(self.refresh)
        self.ref_btn.clicked.connect(self.set_reference_spot)
        self.clear_ref_btn.clicked.connect(self.clear_reference_spot)
        self.copy_btn.clicked.connect(self.copy_table)
        self.metric_box.currentTextChanged.connect(self.settings_changed)
        self.model_box.currentTextChanged.connect(self.settings_changed)
        self.rf_tol.valueChanged.connect(self.settings_changed)
        self.exclude_origin.toggled.connect(self.settings_changed)

    def sync(self):
        proj = self.window.project
        metric = proj.quant_metric if proj.quant_metric in ("area", "height") else "area"
        model = getattr(proj, "cal_model", "linear")
        if model not in ("linear", "linear_zero", "quadratic"):
            model = "linear"
        for widget, setter, value in (
            (self.metric_box, self.metric_box.setCurrentText, metric),
            (self.model_box, self.model_box.setCurrentText, model),
            (self.rf_tol, self.rf_tol.setValue, float(proj.rf_tolerance)),
            (self.exclude_origin, self.exclude_origin.setChecked, bool(proj.exclude_origin)),
        ):
            widget.blockSignals(True)
            setter(value)
            widget.blockSignals(False)

    def settings_changed(self, *_):
        proj = self.window.project
        proj.quant_metric = self.metric_box.currentText()
        proj.cal_model = self.model_box.currentText()
        proj.rf_tolerance = float(self.rf_tol.value())
        proj.exclude_origin = self.exclude_origin.isChecked()
        self.window.dirty = True
        self.window._refresh()
        self.refresh()

    def set_reference_spot(self):
        idx = self.table.currentRow()
        if not 0 <= idx < len(self._last_rows):
            self.window.statusBar().showMessage("Select a row in the Results table first.", 4000)
            return
        row = self._last_rows[idx]
        self.window.push_undo()
        self.window.project.norm_ref_spot = {
            "lane_id": row["lane_id"],
            "rf_min": row["rf_min"],
            "rf_max": row["rf_max"],
        }
        self.window.project.record_audit(f"Set reference spot: {row['lane']} Rf {row['rf']:.3f}")
        self.window.dirty = True
        self.window._refresh()
        self.refresh()

    def clear_reference_spot(self):
        if self.window.project.norm_ref_spot is None:
            return
        self.window.push_undo()
        self.window.project.norm_ref_spot = None
        self.window.dirty = True
        self.window._refresh()
        self.refresh()

    def copy_table(self):
        lines = ["\t".join(self.COLUMNS)]
        for r in range(self.table.rowCount()):
            lines.append("\t".join(
                self.table.item(r, c).text() if self.table.item(r, c) else ""
                for c in range(self.table.columnCount())
            ))
        QtWidgets.QApplication.clipboard().setText("\n".join(lines))
        self.window.statusBar().showMessage("Copied results table (TSV) to clipboard.", 4000)

    def refresh(self, *_):
        win = self.window
        proj = win.project
        self.sync()
        if win.color is None or not (proj.origin and proj.front) or not proj.lanes or not proj.spots:
            self._last_rows = []
            self.summary.setText("Load a project with lanes and spots to quantify.")
            self.table.setRowCount(0)
            self.plot.clear()
            report_panel = getattr(win, "report_panel", None)
            if report_panel:
                report_panel.refresh()
            return

        out = quantify_project(
            win.color,
            proj,
            metric=proj.quant_metric,
            rf_tol=float(proj.rf_tolerance),
            exclude_origin=bool(proj.exclude_origin),
            model=getattr(proj, "cal_model", "linear"),
        )
        fit = out["fit"]
        self.plot.clear()
        self.plot.setLabel("left", "Peak Area" if out["metric"] == "area" else "Peak Height")

        ctrl_points = out["control_points"]
        ctrl_x = [pt["mass"] for pt in ctrl_points]
        ctrl_y = [pt["response"] for pt in ctrl_points]

        if ctrl_x:
            self.plot.plot(ctrl_x, ctrl_y, pen=None, symbol="o", symbolSize=9, symbolBrush="#ffd166")
        if fit is not None and ctrl_x:
            lo_x, hi_x = min(ctrl_x), max(ctrl_x)
            x_line = np.linspace(lo_x * 0.9, hi_x * 1.1 if hi_x > 0 else hi_x + 1.0, 80)
            y_line = np.array([fit.eval_response(float(x)) for x in x_line])
            self.plot.plot(x_line, y_line, pen=pg.mkPen("#4cc9f0", width=2))
            rsd_txt = ""
            if fit.rsd_by_mass:
                parts = [f"{m:g}µg: {r:.1f}%" for m, r in sorted(fit.rsd_by_mass.items())]
                rsd_txt = "  |  %RSD: " + ", ".join(parts)
            self.summary.setText(
                f"{fit.model}: {fit.equation_text()}  |  R² = {fit.r2:.4f}  "
                f"(n={fit.n_points}, anchor Rf={out['anchor_rf']:.3f}){rsd_txt}"
            )
        else:
            need = 3 if out["model"] == "quadratic" else 2
            self.summary.setText(
                f"Need ≥{need} control lanes with mass (µg/mL+µL or µg/ng) and matched peaks."
            )

        rows = out["rows"]
        self._last_rows = rows
        self.table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            flags = []
            if r.get("origin_flag"):
                flags.append("ORIGIN")
            if r.get("extrapolated"):
                flags.append("EXTRAPOLATED")
            if r.get("is_ref"):
                flags.append("REF")
            vals = [
                str(r.get("lane", "")),
                r.get("name", ""),
                r.get("role", ""),
                f"{float(r['rf']):.3f}",
                f"{float(r.get('peak_area', 0.0)):.3f}",
                f"{float(r.get('pct_area', 0.0)):.1f}%",
                "—" if r.get("norm_pct") is None else f"{r['norm_pct']:.1f}%",
                f"{float(r.get('peak_height', 0.0)):.1f}",
                "—" if r.get("est_ug") is None else f"{r['est_ug']:.3f}",
                "—" if r.get("est_mg_ml") is None else f"{r['est_mg_ml']:.3f}",
                ", ".join(flags),
            ]
            for c, text in enumerate(vals):
                item = QtWidgets.QTableWidgetItem(text)
                item.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
                self.table.setItem(i, c, item)
        report_panel = getattr(win, "report_panel", None)
        if report_panel:
            report_panel.refresh()
