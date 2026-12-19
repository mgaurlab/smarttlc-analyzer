"""Main window and program entry point."""
from __future__ import annotations

import argparse
import copy
import platform
import sys
from dataclasses import replace
from importlib import metadata
from pathlib import Path

import cv2
import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets
from rich import box
from rich.markup import escape
from rich.progress import Progress
from rich.table import Table

from .canvas import PlateCanvas
from .config import APP_NAME, IMAGE_EXTS, PROJECT_EXT, VERSION, console
from .imaging import process
from .lanes import applied_mass, line_y
from .spots import lane_point
from .panels.image_panel import ImagePanel
from .panels.lanes_panel import LanesPanel
from .panels.report_panel import ReportPanel
from .panels.results_panel import ResultsPanel
from .panels.spots_panel import SpotsPanel
from .project import Project, compute_sha256, read_image


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.project, self.project_file, self.dirty = Project(), None, False
        self.original = None               # untouched pixels
        self.color = None                  # corrected colour data for profiles
        self._undo_stack: list[dict] = []
        self._redo_stack: list[dict] = []
        self._hover_marker = None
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
        self.lanes_panel = LanesPanel(self)
        lanes_scroll = QtWidgets.QScrollArea(widgetResizable=True)
        lanes_scroll.setWidget(self.lanes_panel)
        tabs.addTab(lanes_scroll, "Lanes")
        self.spots_panel = SpotsPanel(self)
        spots_scroll = QtWidgets.QScrollArea(widgetResizable=True)
        spots_scroll.setWidget(self.spots_panel)
        tabs.addTab(spots_scroll, "Spots")
        self.results_panel = ResultsPanel(self)
        results_scroll = QtWidgets.QScrollArea(widgetResizable=True)
        results_scroll.setWidget(self.results_panel)
        tabs.addTab(results_scroll, "Results")
        self.report_panel = ReportPanel(self)
        report_scroll = QtWidgets.QScrollArea(widgetResizable=True)
        report_scroll.setWidget(self.report_panel)
        tabs.addTab(report_scroll, "Report")
        side = self._dock("Workflow", tabs, QtCore.Qt.RightDockWidgetArea)
        self.setCorner(QtCore.Qt.BottomRightCorner, QtCore.Qt.RightDockWidgetArea)

        self.profile = pg.PlotWidget()     # densitogram, used from Phase 3
        self.profile.setLabel("bottom", "Rf")
        self.profile.setLabel("left", "Signal")
        self.profile.setXRange(-0.05, 1.05)
        self.profile.addLegend()
        self.profile.scene().sigMouseClicked.connect(self.spots_panel.chart_clicked)
        self.profile.scene().sigMouseMoved.connect(self._chart_hovered)
        self._hover_marker = pg.ScatterPlotItem(
            size=10, pen=pg.mkPen("#4cc9f0", width=2), brush=pg.mkBrush(76, 201, 240, 120)
        )
        self._hover_marker.setZValue(50)
        self._hover_marker.hide()
        self.canvas.view.addItem(self._hover_marker, ignoreBounds=True)
        plot = self._dock("Densitogram", self.profile,
                          QtCore.Qt.BottomDockWidgetArea)
        self.resizeDocks([side], [480], QtCore.Qt.Horizontal)
        self.resizeDocks([plot], [220], QtCore.Qt.Vertical)

        self.cursor_label = QtWidgets.QLabel()
        self.statusBar().addPermanentWidget(self.cursor_label)
        self.canvas.cursorMoved.connect(self.cursor_label.setText)
        self.canvas.extra = self.rf_text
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
            "&Edit": [("Undo", keys.Undo, self.undo),
                      ("Redo", keys.Redo, self.redo)],
            "&Image": [("Rotate left", "Ctrl+L", lambda: self.rotate(-1)),
                       ("Rotate right", "Ctrl+R", lambda: self.rotate(1))],
            "&View": [("Fit to window", "Ctrl+0", self.canvas.fit)],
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
        self._undo_stack.clear()
        self._redo_stack.clear()
        sha = compute_sha256(project.image_path)
        sha_warning = ""
        if is_project and project.image_sha256 and sha and sha != project.image_sha256:
            sha_warning = "Warning: source image file changed since project was saved."
            console.log(f"[yellow]{sha_warning}[/yellow]")
        elif not project.image_sha256 and sha:
            project.image_sha256 = sha
        self.image_panel.sync()
        self.project_file = source if is_project else None
        self.canvas.show_image(pixels, auto_range=True)
        self.update_color()
        self.lanes_panel.refresh(select=0)
        self.image_panel.update_scale_label()
        self._refresh()
        if sha_warning:
            self.statusBar().showMessage(sha_warning, 10000)
        else:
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
        if self.project.lanes:
            table = Table(title="Lanes", box=box.ROUNDED)
            for column in ("Name", "Role", "Applied µg"):
                table.add_column(column)
            for lane in self.project.lanes:
                mass = applied_mass(lane)
                table.add_row(escape(lane["name"]), lane["role"],
                              "-" if mass is None else f"{mass:g}")
            console.print(table)
        return True

    # ------------------------------------------------------------ undo / redo
    def _snapshot(self) -> dict:
        p = self.project
        return copy.deepcopy({
            "origin": p.origin,
            "front": p.front,
            "lanes": p.lanes,
            "spots": p.spots,
            "norm_ref_spot": p.norm_ref_spot,
        })

    def _apply_snapshot(self, snap: dict):
        p = self.project
        for key, value in snap.items():
            setattr(p, key, copy.deepcopy(value))
        self.dirty = True
        self._refresh()
        self.lanes_panel.refresh()

    def push_undo(self):
        if self.original is None:
            return
        self._undo_stack.append(self._snapshot())
        if len(self._undo_stack) > 40:
            self._undo_stack = self._undo_stack[-40:]
        self._redo_stack.clear()

    def undo(self):
        if not self._undo_stack:
            self.statusBar().showMessage("Nothing to undo.", 3000)
            return
        self._redo_stack.append(self._snapshot())
        self._apply_snapshot(self._undo_stack.pop())
        self.statusBar().showMessage("Undid last edit.", 3000)

    def redo(self):
        if not self._redo_stack:
            self.statusBar().showMessage("Nothing to redo.", 3000)
            return
        self._undo_stack.append(self._snapshot())
        self._apply_snapshot(self._redo_stack.pop())
        self.statusBar().showMessage("Redid edit.", 3000)

    # ------------------------------------------------------ linked crosshair
    def _chart_hovered(self, scene_pos):
        p = self.project
        lane = self.spots_panel.active()
        vb = self.profile.plotItem.vb
        if (self.color is None or not (p.origin and p.front) or lane is None
                or self.image_panel.markers
                or not vb.sceneBoundingRect().contains(scene_pos)):
            self._hover_marker.hide()
            return
        rf_val = float(vb.mapSceneToView(scene_pos).x())
        if not (-0.05 <= rf_val <= 1.05):
            self._hover_marker.hide()
            return
        x, y = lane_point(lane, p.origin, p.front, rf_val)
        self._hover_marker.setData(pos=[(x, y)])
        self._hover_marker.show()

    def update_color(self):
        self.color = process(self.base(), replace(self.project, channel="color"))

    def rf_text(self, x: float, y: float) -> str:
        p = self.project
        if not (p.origin and p.front) or self.image_panel.markers:
            return ""
        start, stop = line_y(p.origin, x), line_y(p.front, x)
        return f"  Rf {(start - y) / (start - stop):.2f}" if start - stop > 1 else ""

    def confirm_clear(self) -> bool:
        """Geometry changes would misalign lines and lanes."""
        p = self.project
        if not (p.lanes or p.origin):
            return True
        box_ = QtWidgets.QMessageBox
        if box_.question(self, "Clear lines and lanes?",
                         "Cropping or rotating removes the lines and lanes.") != box_.Yes:
            return False
        p.lanes, p.spots, p.origin, p.front = [], [], None, None
        return True

    def base(self) -> np.ndarray:
        return np.ascontiguousarray(np.rot90(self.original, -self.project.rotation))

    def render(self, auto_range: bool = False):
        try:
            self.canvas.show_image(process(self.base(), self.project), auto_range=auto_range)
            self.image_panel.update_scale_label()
            self.update_color()
            self.lanes_panel.refresh()
        except (ValueError, cv2.error) as exc:
            console.log(f"[red]Processing failed:[/red] {escape(str(exc))}")
            self.statusBar().showMessage(str(exc), 8000)

    def rotate(self, turns: int):
        if self.original is None or not self.confirm_clear():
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
