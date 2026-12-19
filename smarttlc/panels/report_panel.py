"""Phase 6 tab: export CSV, Excel (.xlsx), PDF reports and clean annotated PNGs."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from PySide6 import QtWidgets
from rich.markup import escape

from ..config import console
from ..export import (
    RESULTS_HEADERS,
    build_report_data,
    export_csv,
    export_pdf,
    export_plot_qimage,
    export_xlsx,
    numpy_rgb_to_qimage,
    render_annotated_plate,
)
from .base import StagePanel

if TYPE_CHECKING:
    from ..app import MainWindow

DEFAULT_COLUMNS = {
    "Lane", "Name", "Role", "Rf", "Centroid Rf", "Area", "% Area", "Norm %",
    "Height", "FWHM", "Tailing", "S/N", "Est. µg", "Est. mg/mL", "RGB", "Flag",
}


class ReportPanel(StagePanel):
    """Phase 6: export tables, annotated images, and a formatted PDF report."""

    def __init__(self, window: "MainWindow"):
        super().__init__(
            "Export analysis tables as CSV or Excel (.xlsx), save clean annotated "
            "plate PNGs (with optional Rf ruler), or generate an A4 PDF report."
        )
        self.window = window

        self.summary = QtWidgets.QLabel("Open a project to enable exports.")
        self.summary.setWordWrap(True)

        # PDF content options
        self.include_plate = QtWidgets.QCheckBox("Include plate image in PDF")
        self.include_plate.setChecked(True)
        self.include_densito = QtWidgets.QCheckBox("Include densitogram in PDF")
        self.include_densito.setChecked(True)
        self.include_cal = QtWidgets.QCheckBox("Include calibration curve in PDF")
        self.include_cal.setChecked(True)

        # Plate overlay toggles (independent of screen highlight!)
        overlay_group = QtWidgets.QGroupBox("Plate export overlays")
        ov_grid = QtWidgets.QGridLayout(overlay_group)
        self.ov_lines = QtWidgets.QCheckBox("Origin / front lines")
        self.ov_lines.setChecked(True)
        self.ov_lanes = QtWidgets.QCheckBox("Lane outlines")
        self.ov_lanes.setChecked(True)
        self.ov_spots = QtWidgets.QCheckBox("Spot rings & labels")
        self.ov_spots.setChecked(True)
        self.ov_ruler = QtWidgets.QCheckBox("Rf ruler")
        self.ov_ruler.setChecked(True)
        for i, cb in enumerate((self.ov_lines, self.ov_lanes, self.ov_spots, self.ov_ruler)):
            ov_grid.addWidget(cb, i // 2, i % 2)

        # Column picker for CSV / Excel / PDF exports
        col_group = QtWidgets.QGroupBox("Export columns")
        col_grid = QtWidgets.QGridLayout(col_group)
        self.col_checks: dict[str, QtWidgets.QCheckBox] = {}
        for i, header in enumerate(RESULTS_HEADERS):
            cb = QtWidgets.QCheckBox(header)
            cb.setChecked(header in DEFAULT_COLUMNS)
            self.col_checks[header] = cb
            col_grid.addWidget(cb, i // 3, i % 3)

        self.notes = QtWidgets.QPlainTextEdit()
        self.notes.setPlaceholderText("Optional notes to include in the report...")
        self.notes.setMaximumHeight(80)

        self.csv_btn = QtWidgets.QPushButton("Export CSV (.csv)")
        self.xlsx_btn = QtWidgets.QPushButton("Export Excel (.xlsx)")
        self.pdf_btn = QtWidgets.QPushButton("Export PDF Report (.pdf)")
        self.plate_btn = QtWidgets.QPushButton("Save plate PNG")
        self.densito_btn = QtWidgets.QPushButton("Save densitogram PNG")

        self.status_label = QtWidgets.QLabel("")
        self.status_label.setWordWrap(True)

        row_tables = QtWidgets.QHBoxLayout()
        row_tables.addWidget(self.csv_btn)
        row_tables.addWidget(self.xlsx_btn)

        row_images = QtWidgets.QHBoxLayout()
        row_images.addWidget(self.plate_btn)
        row_images.addWidget(self.densito_btn)

        options_box = QtWidgets.QVBoxLayout()
        options_box.addWidget(self.include_plate)
        options_box.addWidget(self.include_densito)
        options_box.addWidget(self.include_cal)
        options_box.addWidget(overlay_group)
        options_box.addWidget(col_group)
        options_box.addWidget(QtWidgets.QLabel("Report notes"))
        options_box.addWidget(self.notes)

        self.body.insertWidget(1, self.summary)
        self.body.insertLayout(2, options_box)
        self.body.insertLayout(3, row_tables)
        self.body.insertWidget(4, self.pdf_btn)
        self.body.insertLayout(5, row_images)
        self.body.insertWidget(6, self.status_label)

        self.csv_btn.clicked.connect(lambda: self._export_dialog("csv"))
        self.xlsx_btn.clicked.connect(lambda: self._export_dialog("xlsx"))
        self.pdf_btn.clicked.connect(lambda: self._export_dialog("pdf"))
        self.plate_btn.clicked.connect(self._save_plate_png)
        self.densito_btn.clicked.connect(self._save_densito_png)

    def selected_columns(self) -> list[str]:
        cols = [h for h, cb in self.col_checks.items() if cb.isChecked()]
        return cols or list(RESULTS_HEADERS)

    def _default_stem(self) -> Path:
        src = self.window.project_file or self.window.project.image_path
        if src:
            return Path(src).with_suffix("")
        return Path("smarttlc_report")

    def build_report(self) -> dict:
        return build_report_data(
            self.window.color,
            self.window.project,
            project_file=self.window.project_file,
            notes=self.notes.toPlainText(),
        )

    def annotated_plate_qimage(self):
        rgb = render_annotated_plate(
            self.window.color,
            self.window.project,
            spots_rows=getattr(self.window.spots_panel, "rows", None),
            show_lines=self.ov_lines.isChecked(),
            show_lanes=self.ov_lanes.isChecked(),
            show_spots=self.ov_spots.isChecked(),
            show_ruler=self.ov_ruler.isChecked(),
        )
        return numpy_rgb_to_qimage(rgb)

    def refresh(self):
        p = self.window.project
        has_image = self.window.color is not None
        has_data = has_image and bool(p.lanes)
        for btn in (self.csv_btn, self.xlsx_btn, self.pdf_btn):
            btn.setEnabled(has_data)
        self.plate_btn.setEnabled(has_image)
        self.densito_btn.setEnabled(has_data)
        if not has_image:
            self.summary.setText("Open a project or plate image to enable exports.")
            return
        self.summary.setText(
            f"Ready: {len(p.lanes)} lane(s), {len(p.spots)} spot(s). "
            "Exported plate images use the overlay toggles below (no selection highlight)."
        )

    def _report_saved(self, target: Path):
        self.status_label.setText(f"Saved: {target}")
        self.window.statusBar().showMessage(f"Exported {target.name}", 6000)
        console.log(f"Exported [green]{escape(target.name)}[/green]")

    def _export_dialog(self, kind: str):
        if self.window.color is None:
            return
        filters = {
            "csv": ("Export CSV", f"{self._default_stem()}_results.csv", "CSV (*.csv)", ".csv"),
            "xlsx": ("Export Excel", f"{self._default_stem()}_report.xlsx", "Excel (*.xlsx)", ".xlsx"),
            "pdf": ("Export PDF Report", f"{self._default_stem()}_report.pdf", "PDF (*.pdf)", ".pdf"),
        }
        title, suggestion, file_filter, ext = filters[kind]
        name, _ = QtWidgets.QFileDialog.getSaveFileName(self, title, suggestion, file_filter)
        if not name:
            return
        target = Path(name)
        if target.suffix.lower() != ext:
            target = target.with_suffix(ext)
        try:
            self.export_to(target, kind)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Export failed", str(exc))
            return
        self._report_saved(target)

    def export_to(self, target: Path, kind: str) -> Path:
        report = self.build_report()
        cols = self.selected_columns()
        if kind == "csv":
            return export_csv(target, report, columns=cols)
        if kind == "xlsx":
            return export_xlsx(target, report, columns=cols)
        if kind == "pdf":
            plate_img = self.annotated_plate_qimage() if self.include_plate.isChecked() else None
            densito_img = export_plot_qimage(self.window.profile) if self.include_densito.isChecked() else None
            cal_img = (
                export_plot_qimage(self.window.results_panel.plot)
                if self.include_cal.isChecked() and report["calibration"] is not None
                else None
            )
            return export_pdf(target, report, plate_img, densito_img, cal_img, columns=cols)
        raise ValueError(f"Unknown export format: {kind}")

    def _save_plate_png(self):
        if self.window.color is None:
            return
        suggestion = f"{self._default_stem()}_plate.png"
        name, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save plate image", suggestion, "PNG (*.png)"
        )
        if not name:
            return
        target = Path(name)
        if target.suffix.lower() != ".png":
            target = target.with_suffix(".png")
        try:
            if not self.annotated_plate_qimage().save(str(target), "PNG"):
                raise OSError(f"Could not write {target}")
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Export failed", str(exc))
            return
        self._report_saved(target)

    def _save_densito_png(self):
        if self.window.color is None:
            return
        suggestion = f"{self._default_stem()}_densitogram.png"
        name, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save densitogram image", suggestion, "PNG (*.png)"
        )
        if not name:
            return
        target = Path(name)
        if target.suffix.lower() != ".png":
            target = target.with_suffix(".png")
        try:
            if not export_plot_qimage(self.window.profile).save(str(target), "PNG"):
                raise OSError(f"Could not write {target}")
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Export failed", str(exc))
            return
        self._report_saved(target)
