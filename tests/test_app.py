from PySide6 import QtCore, QtWidgets

from conftest import DATA


def open_window(qapp):
    from smarttlc.app import MainWindow
    window = MainWindow()
    window.show()
    window.open_path(str(DATA / "uv254_two_lane_plate.tlcproj"))
    qapp.processEvents()
    return window


def test_open_project_shows_lanes_and_spots(qapp):
    window = open_window(qapp)
    assert len(window.project.lanes) == 2 and len(window.spots_panel.rows) >= 3


def test_detect_selected_lane_only(qapp):
    window = open_window(qapp)
    window.project.spots = []
    window.spots_panel.lane_box.setCurrentIndex(1)
    qapp.processEvents()
    window.spots_panel.detect(False)
    assert {r["lane"]["name"] for r in window.spots_panel.rows} == {"Sample-1"}


def test_delete_lane_removes_its_spots(qapp):
    window = open_window(qapp)
    window.lanes_panel.table.selectRow(0)
    window.lanes_panel.delete()
    assert all(s["lane"] != 1 for s in window.project.spots)


def test_rotate_clears_lanes_after_confirmation(qapp, monkeypatch):
    window = open_window(qapp)
    box = QtWidgets.QMessageBox
    monkeypatch.setattr(box, "question", lambda *a, **k: box.Yes)
    window.rotate(1)
    assert not window.project.lanes and not window.project.spots


def handles(window):
    from pyqtgraph import TargetItem
    return sum(isinstance(i, TargetItem) for i in window.lanes_panel.items)


def test_only_selected_lane_has_handles_and_badge(qapp):
    window = open_window(qapp)
    panel = window.lanes_panel
    panel.table.selectRow(1)
    qapp.processEvents()
    assert handles(window) == 8                      # 4 on the lines + 4 on the lane
    assert "Sample-1" in window.canvas.lane_badge.text()
    panel.table.selectRow(0)
    qapp.processEvents()
    assert "Std-1" in window.canvas.lane_badge.text()


def test_plot_checkbox_overlays_lanes(qapp):
    window = open_window(qapp)
    window.lanes_panel.table.item(0, 6).setCheckState(QtCore.Qt.Unchecked)
    window.lanes_panel.plot()
    window.lanes_panel.table.selectRow(1)
    qapp.processEvents()
    assert len(window.profile.listDataItems()) == 1
    window.lanes_panel.table.item(0, 6).setCheckState(QtCore.Qt.Checked)
    window.lanes_panel.plot()
    assert len(window.profile.listDataItems()) == 2


def test_selected_lane_handles_still_tilt(qapp):
    from pyqtgraph import TargetItem
    window = open_window(qapp)
    window.lanes_panel.table.selectRow(0)
    qapp.processEvents()
    top = [i for i in window.lanes_panel.items if isinstance(i, TargetItem)][-4]
    lane = window.project.lanes[0]
    before = lane["top"][0] - lane["bottom"][0]
    top.setPos(top.pos().x() + 60, top.pos().y())
    assert abs((lane["top"][0] - lane["bottom"][0]) - before - 60) < 1


def test_results_tab_wired_and_syncs_settings(qapp):
    from smarttlc.panels.results_panel import ResultsPanel
    window = open_window(qapp)
    panel = window.results_panel
    assert isinstance(panel, ResultsPanel)
    assert panel.table.rowCount() == len(window.project.spots)
    lanes_in_table = {panel.table.item(r, 0).text() for r in range(panel.table.rowCount())}
    assert lanes_in_table == {"Std-1", "Sample-1"}
    panel.metric_box.setCurrentText("height")
    panel.rf_tol.setValue(0.055)
    panel.exclude_origin.setChecked(False)
    assert window.project.quant_metric == "height"
    assert abs(window.project.rf_tolerance - 0.055) < 1e-6
    assert window.project.exclude_origin is False
    assert window.dirty is True


def test_click_outside_plate_clears_lane_selection(qapp):
    window = open_window(qapp)
    panel = window.lanes_panel
    panel.table.selectRow(0)
    qapp.processEvents()
    assert handles(window) == 8

    class DummyEvent:
        def button(self):
            return QtCore.Qt.LeftButton

        def scenePos(self):
            return window.canvas.view.mapViewToScene(QtCore.QPointF(-50, 500))

    window.spots_panel.plate_clicked(DummyEvent())
    qapp.processEvents()
    panel.plot()
    assert panel.table.currentRow() == -1
    assert handles(window) == 4                      # only origin/front line handles
    assert window.canvas.lane_badge.isHidden()
    assert window.spots_panel.lane_box.currentIndex() == -1
    assert all(item.opts["pen"].width() == 1 for item in window.profile.listDataItems())


def test_report_tab_wired_and_exports(qapp, tmp_path):
    from smarttlc.panels.report_panel import ReportPanel

    window = open_window(qapp)
    panel = window.report_panel
    assert isinstance(panel, ReportPanel)
    assert panel.csv_btn.isEnabled()
    assert panel.xlsx_btn.isEnabled()
    assert panel.pdf_btn.isEnabled()

    panel.notes.setPlainText("Test run notes")
    csv_file = panel.export_to(tmp_path / "out.csv", "csv")
    xlsx_file = panel.export_to(tmp_path / "out.xlsx", "xlsx")
    pdf_file = panel.export_to(tmp_path / "out.pdf", "pdf")

    assert csv_file.stat().st_size > 0
    assert xlsx_file.stat().st_size > 0
    assert pdf_file.read_bytes().startswith(b"%PDF-")


def test_view_gamma_colormap_and_undo_redo_and_split(qapp):
    import numpy as np
    window = open_window(qapp)

    # Gamma & heat map transform display without changing underlying pixels
    before_pixels = window.canvas.pixels.copy()
    window.image_panel.gamma_slider.setValue(180)
    window.image_panel.colormap_box.setCurrentText("inferno")
    qapp.processEvents()
    assert np.array_equal(window.canvas.pixels, before_pixels)
    assert "gamma 1.80" in window.canvas.badge.text()
    assert "inferno" in window.canvas.badge.text()

    # Add bend node + Undo / Redo
    window.lanes_panel.table.selectRow(0)
    window.lanes_panel.add_bend()
    assert len(window.project.lanes[0]["bends"]) == 1
    window.undo()
    assert not window.project.lanes[0].get("bends")
    window.redo()
    assert len(window.project.lanes[0]["bends"]) == 1

    # Split spot in active lane
    lane = window.project.lanes[0]
    spot = [s for s in window.project.spots if s["lane"] == lane["id"]][0]
    mid_rf = 0.5 * (spot["rf_min"] + spot["rf_max"])
    count_before = len(window.project.spots)
    assert window.spots_panel.split_at(lane, mid_rf) is True
    assert len(window.project.spots) == count_before + 1

    # Annotated plate export includes Rf ruler margin
    plate_img = window.report_panel.annotated_plate_qimage()
    assert plate_img.width() > window.color.shape[1]
