"""The Project record saved in .tlcproj files, and image loading."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

@dataclass
class Project:
    """Everything needed to reproduce an analysis. Later phases fill the lists."""
    image_path: str = ""
    rotation: int = 0                      # clockwise quarter turns
    crop: list | None = None               # four plate corners
    origin: list | None = None             # [[x1, y1], [x2, y2]]
    front: list | None = None
    densito_channel: str = "green"
    rf_window: list = field(default_factory=lambda: [0.03, 0.97])   # detection window
    spot_sens: int = 6                     # minimum height, multiples of noise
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
