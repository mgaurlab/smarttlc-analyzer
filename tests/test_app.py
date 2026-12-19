from PySide6 import QtWidgets

from conftest import DATA


def open_window(qapp):
    from smarttlc.app import MainWindow
    window = MainWindow()
    window.show()
    window.open_path(str(DATA / "uv254_plate.tlcproj"))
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
