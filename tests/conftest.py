import os
import sys
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pytest

DATA = ROOT / "test_data"


@pytest.fixture(scope="session")
def project():
    from smarttlc.project import Project
    return Project.load(DATA / "uv254_plate.tlcproj")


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
