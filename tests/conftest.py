import os
import sys
from dataclasses import replace
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"      # never open real windows in tests
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pytest

DATA = ROOT / "test_data"


@pytest.fixture(scope="session")
def project():
    from smarttlc.project import Project
    return Project.load(DATA / "uv254_two_lane_plate.tlcproj")


@pytest.fixture(scope="session")
def color(project):
    from smarttlc.imaging import process
    from smarttlc.project import read_image
    base = np.ascontiguousarray(np.rot90(read_image(project.image_path), -project.rotation))
    return process(base, replace(project, channel="color"))


@pytest.fixture(scope="session")
def qapp():
    from PySide6 import QtWidgets
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(autouse=True)
def no_blocking_dialogs(monkeypatch):
    """A modal dialog would wait forever in a test, so make it fail instead."""
    from PySide6 import QtWidgets

    def refuse(*args, **kwargs):
        raise AssertionError("A dialog opened during a test: " + " | ".join(
            str(a) for a in args if isinstance(a, str)))

    for name in ("question", "warning", "information", "critical", "about"):
        monkeypatch.setattr(QtWidgets.QMessageBox, name, refuse)
