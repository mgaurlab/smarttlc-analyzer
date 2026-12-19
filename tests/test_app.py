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
