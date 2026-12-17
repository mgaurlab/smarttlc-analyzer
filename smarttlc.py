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
from dataclasses import asdict, dataclass, field, fields, replace
from importlib import metadata
from pathlib import Path

from rich import box
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.progress import Progress
from rich.table import Table

APP_NAME, VERSION = "SmartTLC Analyzer", "0.2.2"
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


def corners_valid(points) -> bool:
    if len(points) != 4:
        return False
    pts = order_corners(points)
    sides = np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1)
    w, h = int(max(sides[0], sides[2])), int(max(sides[1], sides[3]))
    return min(w, h) >= 20 and bool(cv2.isContourConvex(pts))


def straighten(img: np.ndarray, corners) -> np.ndarray:
    pts = order_corners(corners)
    sides = np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1)
    w, h = int(max(sides[0], sides[2])), int(max(sides[1], sides[3]))
    if not corners_valid(points=corners):
        raise ValueError("Corners must form a convex shape at least 20 px wide.")
    target = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(pts, target), (w, h))


def flatten_light(img: np.ndarray, polarity: str, scale: int,
                  neutral: bool = False) -> np.ndarray:
    """Divide by a background estimated with a window larger than any spot."""
    h, w = img.shape[:2]
    f = min(1.0, 1000 / max(h, w))
    small = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    k = max(3, int(min(small.shape[:2]) * scale / 100)) | 1
    op = cv2.MORPH_CLOSE if polarity == "dark" else cv2.MORPH_OPEN
    bg = cv2.morphologyEx(small, op, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    bg = cv2.resize(cv2.GaussianBlur(bg, (0, 0), k / 3), (w, h)).astype(np.float32)
    # neutral=True (viewing only) maps every channel to one grey level
    target = bg.mean() if neutral else bg.mean(axis=(0, 1))
    gain = target / np.maximum(bg, 1)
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
        self.pixels = None                 # analysis data
        self.transform = None              # display-only adjustment
        self.badge = QtWidgets.QLabel(self)
        self.badge.setStyleSheet("background:#ffd166; color:#151326; padding:3px 8px")
        self.badge.move(8, 8)
        self.badge.hide()
        self.scene().sigMouseMoved.connect(self._report)

    def show_image(self, pixels: np.ndarray, auto_range: bool = False) -> None:
        # keep the user's zoom unless asked to fit or the image size changed
        if self.pixels is None or self.pixels.shape[:2] != pixels.shape[:2]:
            auto_range = True
        self.pixels = pixels
        shown = self.transform(pixels) if self.transform else pixels
        self.item.setImage(shown, levels=(0, 255))
        if auto_range:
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
        self.timer.timeout.connect(lambda: window.render(auto_range=False))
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
        self.scale_label = QtWidgets.QLabel("20%")
        scale_row = QtWidgets.QHBoxLayout()
        scale_row.addWidget(self.scale)
        scale_row.addWidget(self.scale_label)
        reset = QtWidgets.QPushButton("Reset adjustments")
        for widget in (self.select, self.apply, clear):
            form.addRow(widget)
        form.addRow("Channel", self.channel)
        form.addRow(self.correct)
        form.addRow("Spots are", self.polarity)
        form.addRow("Background window", scale_row)
        compare = QtWidgets.QPushButton("Hold to compare (no correction)")
        compare.pressed.connect(self.show_uncorrected)
        compare.released.connect(window.render)
        form.addRow(compare)
        form.addRow(reset)
        self.body.insertLayout(1, form)
        self.neutral = QtWidgets.QCheckBox("Neutral background (faint spots)")
        self.invert = QtWidgets.QCheckBox("Invert")
        self.black = QtWidgets.QSlider(QtCore.Qt.Horizontal, maximum=254)
        self.white = QtWidgets.QSlider(QtCore.Qt.Horizontal, minimum=1, maximum=255)
        self.white.setValue(255)
        auto = QtWidgets.QPushButton("Auto contrast")
        plain = QtWidgets.QPushButton("Reset view")
        group = QtWidgets.QGroupBox("View only (data unchanged)")
        view = QtWidgets.QFormLayout(group)
        view.addRow(self.neutral)
        view.addRow(self.invert)
        view.addRow("Black level", self.black)
        view.addRow("White level", self.white)
        view.addRow(auto)
        view.addRow(plain)
        self.body.insertWidget(2, group)
        for signal in (self.neutral.toggled, self.invert.toggled,
                       self.black.valueChanged, self.white.valueChanged):
            signal.connect(self.refresh_view)
        auto.clicked.connect(self.auto_contrast)
        plain.clicked.connect(self.reset_view)
        self.sync()
        self.select.clicked.connect(self.start)
        self.apply.clicked.connect(self.finish)
        clear.clicked.connect(lambda: self.change(crop=None, auto_range=True))
        reset.clicked.connect(lambda: self.change(
            channel="color", correct=False, polarity="dark", bg_scale=20, auto_range=False))
        self.channel.currentTextChanged.connect(lambda v: self.change(channel=v))
        self.correct.toggled.connect(lambda v: self.change(correct=v))
        self.polarity.currentTextChanged.connect(lambda v: self.change(polarity=v))
        self.scale.valueChanged.connect(self._on_scale_changed)

    def neutralised(self, pixels: np.ndarray) -> np.ndarray:
        if not self.neutral.isChecked() or self.markers:
            return pixels
        p = self.window.project
        return flatten_light(pixels, p.polarity, p.bg_scale, neutral=True)

    def view_image(self, pixels: np.ndarray) -> np.ndarray:
        """What the screen shows. Analysis code must use canvas.pixels."""
        low, high = self.black.value(), max(self.white.value(), self.black.value() + 1)
        lut = np.clip((np.arange(256) - low) * 255 / (high - low), 0, 255).astype(np.uint8)
        names = [name for name, active in (
            ("neutral", self.neutral.isChecked()), ("inverted", self.invert.isChecked()),
            ("contrast", (low, high) != (0, 255))) if active]
        badge = self.window.canvas.badge
        badge.setText("View only: " + ", ".join(names))
        badge.adjustSize()
        badge.setVisible(bool(names))
        if self.invert.isChecked():
            lut = 255 - lut
        return cv2.LUT(self.neutralised(pixels), lut)

    def refresh_view(self, *_):
        if self.window.canvas.pixels is not None:
            self.window.canvas.show_image(self.window.canvas.pixels)

    def auto_contrast(self):
        if self.window.canvas.pixels is None:
            return
        shown = self.neutralised(self.window.canvas.pixels)
        low, high = np.percentile(shown, [0.5, 99.5]).astype(int)
        self.black.setValue(int(low))
        self.white.setValue(int(high))

    def reset_view(self):
        self.neutral.setChecked(False)
        self.invert.setChecked(False)
        self.black.setValue(0)
        self.white.setValue(255)

    def show_uncorrected(self):
        if self.window.original is None or self.markers:
            return
        plain = replace(self.window.project, correct=False)
        self.window.canvas.show_image(process(self.window.base(), plain))

    def update_scale_label(self):
        percent = self.window.project.bg_scale
        side = min(self.window.canvas.pixels.shape[:2])
        self.scale_label.setText(f"{percent}% (~{side * percent // 100} px)")

    def _on_scale_changed(self, v: int):
        self.scale_label.setText(f"{v}%")
        self.change(bg_scale=v)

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
        self.scale_label.setText(f"{p.bg_scale}%")
        for widget in widgets:
            widget.blockSignals(False)

    def change(self, auto_range: bool = False, **settings):
        if self.window.original is None:
            return
        self.cancel()
        for name, value in settings.items():
            setattr(self.window.project, name, value)
        self.window.dirty = True
        self.window._refresh()
        self.sync()
        if auto_range:
            self.timer.stop()
            self.window.render(auto_range=True)
        else:
            self.timer.start()

    def start(self):
        if self.window.original is None:
            return
        self.cancel()
        base = self.window.base()
        self.window.canvas.show_image(base, auto_range=True)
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
        self.refresh_view()
        self.apply.setEnabled(True)

    def points(self) -> list:
        return [[m.pos().x(), m.pos().y()] for m in self.markers]

    def draw(self):
        if len(self.markers) == 4:
            pts = order_corners(self.points())
            valid = corners_valid(self.points())
            self.outline.setPen(pg.mkPen("#ffd166" if valid else "#ef476f", width=2))
            self.apply.setEnabled(valid)
            closed = np.vstack([pts, pts[:1]])
            self.outline.setData(closed[:, 0], closed[:, 1])

    def finish(self):
        points = self.points()
        try:
            straighten(self.window.base(), points)
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Check the corners", str(exc))
            return
        self.change(crop=points, auto_range=True)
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
        scroll = QtWidgets.QScrollArea(widgetResizable=True)
        scroll.setWidget(self.image_panel)
        tabs.addTab(scroll, "Image")
        self.canvas.transform = self.image_panel.view_image
        for title, description, phase in STAGES:
            tabs.addTab(StagePanel(description, phase), title)
        side = self._dock("Workflow", tabs, QtCore.Qt.RightDockWidgetArea)
        self.setCorner(QtCore.Qt.BottomRightCorner, QtCore.Qt.RightDockWidgetArea)

        self.profile = pg.PlotWidget()     # densitogram, used from Phase 3
        self.profile.setLabel("bottom", "Rf")
        self.profile.setLabel("left", "Signal")
        self.profile.setXRange(0, 1)
        self.profile.setYRange(0, 1)
        self.profile.setMouseEnabled(False, False)    # until Phase 3
        self.profile.setMenuEnabled(False)
        self.profile.hideButtons()
        plot = self._dock("Densitogram", self.profile,
                          QtCore.Qt.BottomDockWidgetArea)
        self.resizeDocks([side], [360], QtCore.Qt.Horizontal)
        self.resizeDocks([plot], [220], QtCore.Qt.Vertical)

        self.cursor_label = QtWidgets.QLabel()
        self.statusBar().addPermanentWidget(self.cursor_label)
        self.canvas.cursorMoved.connect(self.cursor_label.setText)
        self.profile.plotItem.layout.setContentsMargins(4, 12, 12, 4)
        self.statusBar().setMinimumHeight(28)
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
        self.canvas.pixels = None
        self.image_panel.reset_view()
        self.original = original
        self.project, self.dirty = project, False
        self.image_panel.sync()
        self.project_file = source if is_project else None
        self.canvas.show_image(pixels, auto_range=True)
        self.image_panel.update_scale_label()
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

    def render(self, auto_range: bool = False):
        try:
            self.canvas.show_image(process(self.base(), self.project), auto_range=auto_range)
            self.image_panel.update_scale_label()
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
        self.render(auto_range=True)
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
