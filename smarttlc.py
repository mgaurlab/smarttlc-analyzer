#!/usr/bin/env python3
"""SmartTLC Analyzer - open-source TLC plate image analysis (Phase 2: image preparation).

Usage:  python smarttlc.py [image-or-project]      python smarttlc.py --check
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from dataclasses import asdict, dataclass, field, fields
from importlib import metadata
from pathlib import Path

from rich import box
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.progress import Progress
from rich.table import Table

APP_NAME, VERSION = "SmartTLC Analyzer", "0.2.0"
PROJECT_EXT = ".tlcproj"
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
console = Console()

try:
    import cv2
    import numpy as np
    import pyqtgraph as pg
    from PIL import Image, ImageOps
    from PySide6 import QtCore, QtGui, QtWidgets
except ImportError as exc:
    console.print(Panel(f"Missing dependency: {escape(str(exc))}\n"
                        "Run: pip install -r requirements.txt",
                        border_style="red", box=box.ROUNDED))
    sys.exit(1)


# ====================================================== data model (no Qt)
@dataclass
class Project:
    """Everything needed to reproduce an analysis. Later phases fill the lists."""
    image_path: str = ""
    rotation: int = 0                      # clockwise quarter turns
    crop: list | None = None               # four plate corners
    origin_y: float | None = None          # Phase 3
    front_y: float | None = None           # Phase 3
    lanes: list = field(default_factory=list)
    spots: list = field(default_factory=list)   # Phase 4
    channel: str = "color"
    correct: bool = False
    polarity: str = "dark"                 # spots darker or brighter
    bg_scale: int = 20                     # background window, % of short side
    format_version: int = 1

    def save(self, path: Path) -> None:
        data = asdict(self)
        if self.image_path:                # relative, so folders can be moved
            data["image_path"] = os.path.relpath(self.image_path, path.parent)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Project":
        data = json.loads(path.read_text(encoding="utf-8"))
        known = {f.name for f in fields(cls)}
        project = cls(**{k: v for k, v in data.items() if k in known})
        if project.image_path:
            project.image_path = str((path.parent / project.image_path).resolve())
        return project


def read_image(path: str) -> np.ndarray:
    with Image.open(path) as img:
        return np.asarray(ImageOps.exif_transpose(img).convert("RGB"))


# ======================================================= image processing
def order_corners(points) -> np.ndarray:
    """Return corners as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(points, dtype=np.float32)
    rel = pts - pts.mean(axis=0)
    pts = pts[np.argsort(np.arctan2(rel[:, 1], rel[:, 0]))]
    return np.roll(pts, -int(np.argmin(pts.sum(axis=1))), axis=0)


def straighten(img: np.ndarray, corners) -> np.ndarray:
    pts = order_corners(corners)
    sides = np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1)
    w, h = int(max(sides[0], sides[2])), int(max(sides[1], sides[3]))
    if min(w, h) < 20 or not cv2.isContourConvex(pts):
        raise ValueError("Corners must form a convex shape at least 20 px wide.")
    target = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(pts, target), (w, h))


def flatten_light(img: np.ndarray, polarity: str, scale: int) -> np.ndarray:
    """Divide by a background estimated with a window larger than any spot."""
    h, w = img.shape[:2]
    f = min(1.0, 600 / max(h, w))
    small = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    k = max(3, int(min(small.shape[:2]) * scale / 100)) | 1
    op = cv2.MORPH_CLOSE if polarity == "dark" else cv2.MORPH_OPEN
    bg = cv2.morphologyEx(small, op, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    bg = cv2.resize(cv2.GaussianBlur(bg, (0, 0), k / 3), (w, h)).astype(np.float32)
    gain = bg.mean(axis=(0, 1)) / np.maximum(bg, 1)
    return np.clip(img * gain, 0, 255).astype(np.uint8)


def process(base: np.ndarray, project: Project) -> np.ndarray:
    """Non-destructive pipeline applied to the rotated original."""
    img = straighten(base, project.crop) if project.crop else base
    if project.channel == "gray":
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    elif project.channel != "color":
        img = img[..., ["red", "green", "blue"].index(project.channel)]
    img = np.ascontiguousarray(img)
    if project.correct:
        img = flatten_light(img, project.polarity, project.bg_scale)
    return img


# ================================================================ widgets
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
        self.pixels = None
        self.scene().sigMouseMoved.connect(self._report)

    def show_image(self, pixels: np.ndarray) -> None:
        self.pixels = pixels
        self.item.setImage(pixels, levels=(0, 255))
        self.view.autoRange()

    def _report(self, pos) -> None:
        if self.pixels is None:
            return
        p = self.view.mapSceneToView(pos)
        x, y = int(p.x()), int(p.y())
        h, w = self.pixels.shape[:2]
        inside = 0 <= p.x() < w and 0 <= p.y() < h
        rgb = ", ".join(map(str, np.atleast_1d(self.pixels[y, x]))) if inside else ""
        self.cursorMoved.emit(f"x {x}  y {y}  value {rgb}" if inside else "")


class StagePanel(QtWidgets.QWidget):
    """Base class for a workflow stage. Each later phase subclasses this."""

    def __init__(self, description: str, phase: int | None = None):
        super().__init__()
        self.body = QtWidgets.QVBoxLayout(self)
        planned = [f"Planned for Phase {phase}."] if phase else []
        for text in [description] + planned:
            label = QtWidgets.QLabel(text, wordWrap=True)
            self.body.addWidget(label)
        self.body.addStretch()


class ImagePanel(StagePanel):
    """Phase 2 controls: corners, channel and illumination correction."""

    def __init__(self, window: "MainWindow"):
        super().__init__("Select the four plate corners to crop or straighten.")
        self.window = window
        self.markers, self.outline = [], None
        self.timer = QtCore.QTimer(self, singleShot=True, interval=150)
        self.timer.timeout.connect(window.render)
        form = QtWidgets.QFormLayout()
        self.select = QtWidgets.QPushButton("Select corners")
        self.apply = QtWidgets.QPushButton("Apply corners", enabled=False)
        clear = QtWidgets.QPushButton("Remove crop")
        self.channel = QtWidgets.QComboBox()
        self.channel.addItems(["color", "gray", "red", "green", "blue"])
        self.correct = QtWidgets.QCheckBox("Correct uneven illumination")
        self.polarity = QtWidgets.QComboBox()
        self.polarity.addItems(["dark", "bright"])
        self.scale = QtWidgets.QSlider(QtCore.Qt.Horizontal, minimum=5, maximum=50)
        reset = QtWidgets.QPushButton("Reset adjustments")
        for widget in (self.select, self.apply, clear):
            form.addRow(widget)
        form.addRow("Channel", self.channel)
        form.addRow(self.correct)
        form.addRow("Spots are", self.polarity)
        form.addRow("Background window", self.scale)
        form.addRow(reset)
        self.body.insertLayout(1, form)
        self.sync()
        self.select.clicked.connect(self.start)
        self.apply.clicked.connect(self.finish)
        clear.clicked.connect(lambda: self.change(crop=None))
        reset.clicked.connect(lambda: self.change(
            crop=None, channel="color", correct=False, polarity="dark", bg_scale=20))
        self.channel.currentTextChanged.connect(lambda v: self.change(channel=v))
        self.correct.toggled.connect(lambda v: self.change(correct=v))
        self.polarity.currentTextChanged.connect(lambda v: self.change(polarity=v))
        self.scale.valueChanged.connect(lambda v: self.change(bg_scale=v))

    def sync(self):
        """Show the project's settings without triggering changes."""
        p = self.window.project
        widgets = (self.channel, self.correct, self.polarity, self.scale)
        for widget in widgets:
            widget.blockSignals(True)
        self.channel.setCurrentText(p.channel)
        self.correct.setChecked(p.correct)
        self.polarity.setCurrentText(p.polarity)
        self.scale.setValue(p.bg_scale)
        for widget in widgets:
            widget.blockSignals(False)

    def change(self, **settings):
        if self.window.original is None:
            return
        self.cancel()
        for name, value in settings.items():
            setattr(self.window.project, name, value)
        self.window.dirty = True
        self.window._refresh()
        self.sync()
        self.timer.start()

    def start(self):
        if self.window.original is None:
            return
        self.cancel()
        base = self.window.base()
        self.window.canvas.show_image(base)
        h, w = base.shape[:2]
        corners = self.window.project.crop or [
            [w * .05, h * .05], [w * .95, h * .05],
            [w * .95, h * .95], [w * .05, h * .95]]
        view = self.window.canvas.view
        self.outline = pg.PlotCurveItem(pen=pg.mkPen("#ffd166", width=2))
        view.addItem(self.outline)
        for x, y in corners:
            marker = pg.TargetItem((x, y), size=16, pen="#ffd166")
            view.addItem(marker)
            self.markers.append(marker)
            marker.sigPositionChanged.connect(self.draw)
        self.draw()
        self.apply.setEnabled(True)

    def points(self) -> list:
        return [[m.pos().x(), m.pos().y()] for m in self.markers]

    def draw(self):
        if len(self.markers) == 4:
            pts = order_corners(self.points())
            pts = np.vstack([pts, pts[:1]])
            self.outline.setData(pts[:, 0], pts[:, 1])

    def finish(self):
        points = self.points()
        try:
            straighten(self.window.base(), points)
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Check the corners", str(exc))
            return
        self.change(crop=points)
        console.log("Plate corners applied")

    def cancel(self):
        for item in self.markers + ([self.outline] if self.outline else []):
            self.window.canvas.view.removeItem(item)
        self.markers, self.outline = [], None
        self.apply.setEnabled(False)


STAGES = [
    ("Lanes", "Place the origin, solvent front and lanes.", 3),
    ("Spots", "Detect, highlight and edit spots.", 4),
    ("Results", "Rf values, calibration and concentrations.", 5),
    ("Report", "Export tables and a PDF report.", 6),
]


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.project, self.project_file, self.dirty = Project(), None, False
        self.original = None               # untouched pixels
        self.resize(1200, 800)
        self.setAcceptDrops(True)

        self.canvas = PlateCanvas()
        self.setCentralWidget(self.canvas)

        tabs = QtWidgets.QTabWidget()
        self.image_panel = ImagePanel(self)
        tabs.addTab(self.image_panel, "Image")
        for title, description, phase in STAGES:
            tabs.addTab(StagePanel(description, phase), title)
        side = self._dock("Workflow", tabs, QtCore.Qt.RightDockWidgetArea)
        self.setCorner(QtCore.Qt.BottomRightCorner, QtCore.Qt.RightDockWidgetArea)

        self.profile = pg.PlotWidget()     # densitogram, used from Phase 3
        self.profile.setLabel("bottom", "Rf")
        self.profile.setLabel("left", "Signal")
        self.profile.setXRange(0, 1)
        plot = self._dock("Densitogram", self.profile,
                          QtCore.Qt.BottomDockWidgetArea)
        self.resizeDocks([side], [360], QtCore.Qt.Horizontal)
        self.resizeDocks([plot], [220], QtCore.Qt.Vertical)

        self.cursor_label = QtWidgets.QLabel()
        self.statusBar().addPermanentWidget(self.cursor_label)
        self.canvas.cursorMoved.connect(self.cursor_label.setText)
        self._build_menus()
        self._refresh()
        self.statusBar().showMessage("Open or drop a plate image to begin.")

    def _dock(self, title, widget, area):
        dock = QtWidgets.QDockWidget(title, self)
        dock.setObjectName(title)
        dock.setWidget(widget)
        self.addDockWidget(area, dock)
        return dock

    def _build_menus(self):
        keys = QtGui.QKeySequence
        menus = {
            "&File": [("Open…", keys.Open, self.open_dialog),
                      ("Save project", keys.Save, self.save),
                      ("Save project as…", keys.SaveAs, lambda: self.save(True)),
                      ("Quit", keys.Quit, self.close)],
            "&Image": [("Rotate left", "Ctrl+L", lambda: self.rotate(-1)),
                       ("Rotate right", "Ctrl+R", lambda: self.rotate(1))],
            "&View": [("Fit to window", "Ctrl+0", self.canvas.view.autoRange)],
            "&Help": [("About", None, self.about)],
        }
        toolbar = self.addToolBar("Main")
        toolbar.setObjectName("Main")
        for menu_name, entries in menus.items():
            menu = self.menuBar().addMenu(menu_name)
            for text, shortcut, slot in entries:
                action = menu.addAction(text)
                if shortcut is not None:
                    action.setShortcut(shortcut)
                action.triggered.connect(lambda _=False, f=slot: f())
                if menu_name in ("&File", "&Image") and text in (
                        "Open…", "Save project", "Rotate left", "Rotate right"):
                    toolbar.addAction(action)

    # ---------------------------------------------------------- file actions
    def open_dialog(self):
        patterns = " ".join(f"*{e}" for e in IMAGE_EXTS + (PROJECT_EXT,))
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open", "", f"Plates and projects ({patterns});;All files (*)")
        if path:
            self.open_path(path)

    def open_path(self, path: str):
        if not self.confirm_discard():
            return
        try:
            source = Path(path).resolve()
            is_project = source.suffix.lower() == PROJECT_EXT
            project = Project.load(source) if is_project else Project(str(source))
            original = read_image(project.image_path)
            pixels = process(np.ascontiguousarray(
                np.rot90(original, -project.rotation)), project)
        except Exception as exc:           # show any load failure to the user
            console.log(f"[red]Could not open:[/red] {escape(str(exc))}")
            QtWidgets.QMessageBox.warning(self, "Could not open file", str(exc))
            return
        self.image_panel.cancel()
        self.original = original
        self.project, self.dirty = project, False
        self.image_panel.sync()
        self.project_file = source if is_project else None
        self.canvas.show_image(pixels)
        self._refresh()
        self.statusBar().clearMessage()
        console.log(f"Opened [cyan]{escape(source.name)}[/cyan] "
                    f"({pixels.shape[1]} x {pixels.shape[0]} px)")

    def save(self, ask: bool = False) -> bool:
        if not self.project.image_path:
            return False
        target = self.project_file
        if ask or target is None:
            suggestion = str(Path(self.project.image_path).with_suffix(PROJECT_EXT))
            name, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, "Save project", suggestion, f"Project (*{PROJECT_EXT})")
            if not name:
                return False
            target = Path(name).with_suffix(PROJECT_EXT)
        try:
            self.project.save(target)
        except OSError as exc:
            QtWidgets.QMessageBox.warning(self, "Could not save", str(exc))
            return False
        self.project_file, self.dirty = target, False
        self._refresh()
        console.log(f"Saved [green]{escape(target.name)}[/green]")
        return True

    def base(self) -> np.ndarray:
        return np.ascontiguousarray(np.rot90(self.original, -self.project.rotation))

    def render(self):
        try:
            self.canvas.show_image(process(self.base(), self.project))
        except (ValueError, cv2.error) as exc:
            console.log(f"[red]Processing failed:[/red] {escape(str(exc))}")
            self.statusBar().showMessage(str(exc), 8000)

    def rotate(self, turns: int):
        if self.original is None:
            return
        self.image_panel.cancel()
        for _ in range(turns % 4):         # move saved corners with the image
            if self.project.crop:
                height = self.base().shape[0]
                self.project.crop = [[height - y, x] for x, y in self.project.crop]
            self.project.rotation = (self.project.rotation + 1) % 4
        self.render()
        self.dirty = True
        self._refresh()

    def confirm_discard(self) -> bool:
        if not self.dirty:
            return True
        box_ = QtWidgets.QMessageBox
        answer = box_.question(self, "Unsaved changes", "Save changes first?",
                               box_.Save | box_.Discard | box_.Cancel)
        if answer == box_.Save:
            return self.save()
        return answer == box_.Discard

    def about(self):
        QtWidgets.QMessageBox.about(
            self, "About", f"{APP_NAME} {VERSION}\nOpen-source TLC analysis.")

    def _refresh(self):
        source = self.project_file or self.project.image_path
        name = f"{Path(source).name} - " if source else ""
        self.setWindowTitle(f"{'* ' if self.dirty else ''}{name}{APP_NAME}")

    # ----------------------------------------------------------- Qt events
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        path = event.mimeData().urls()[0].toLocalFile()
        if path:
            self.open_path(path)

    def closeEvent(self, event):
        event.accept() if self.confirm_discard() else event.ignore()


# ================================================================== entry
def environment_table() -> Table:
    table = Table(title=f"{APP_NAME} {VERSION}", box=box.ROUNDED)
    table.add_column("Component")
    table.add_column("Version")
    table.add_row("Python", platform.python_version())
    with Progress(console=console, transient=True) as progress:
        names = ["PySide6", "pyqtgraph", "numpy", "Pillow", "opencv-python-headless", "rich"]
        for name in progress.track(names, description="Checking"):
            table.add_row(name, metadata.version(name))
    return table


def main() -> int:
    parser = argparse.ArgumentParser(description=APP_NAME)
    parser.add_argument("file", nargs="?", help="plate image or .tlcproj")
    parser.add_argument("--check", action="store_true",
                        help="print versions and exit")
    args = parser.parse_args()
    console.print(environment_table())
    if args.check:
        return 0
    app = QtWidgets.QApplication(sys.argv[:1])
    app.setApplicationName(APP_NAME)
    window = MainWindow()
    window.show()
    if args.file:
        window.open_path(args.file)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
