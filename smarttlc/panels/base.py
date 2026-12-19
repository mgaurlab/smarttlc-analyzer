"""Base class for workflow tabs."""
from __future__ import annotations

from PySide6 import QtWidgets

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
