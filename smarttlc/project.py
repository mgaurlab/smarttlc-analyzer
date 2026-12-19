"""The Project record saved in .tlcproj files, and image loading."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def compute_sha256(path: str | Path) -> str:
    """Return hex SHA-256 checksum of a file, or empty string if unreadable."""
    h = hashlib.sha256()
    try:
        with Path(path).open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    except OSError:
        return ""
    return h.hexdigest()


@dataclass
class Project:
    """Everything needed to reproduce an analysis. Later phases fill the lists."""
    image_path: str = ""
    image_sha256: str = ""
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
    baseline_radius: int = 201             # rolling-open window in Rf * 1000 samples
    baseline_mode: str = "rolling"         # "rolling" or "local" (per-spot foot line)
    plot_stacked: bool = False             # waterfall offset on densitogram
    plot_line_width: int = 2               # active lane line width on densitogram
    view_gamma: float = 1.0                # view-only gamma
    view_colormap: str = "none"            # view-only false colour LUT
    quant_metric: str = "area"
    cal_model: str = "linear"              # "linear", "linear_zero", "quadratic"
    rf_tolerance: float = 0.04
    exclude_origin: bool = True
    norm_ref_spot: dict | None = None      # {"lane_id", "rf_min", "rf_max"} for Norm %
    audit_log: list = field(default_factory=list)
    format_version: int = 2

    def record_audit(self, action: str) -> None:
        self.audit_log.append({
            "at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "action": str(action),
        })
        if len(self.audit_log) > 200:
            self.audit_log = self.audit_log[-200:]

    def save(self, path: Path) -> None:
        if self.image_path and not self.image_sha256:
            self.image_sha256 = compute_sha256(self.image_path)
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
        img = ImageOps.exif_transpose(img)
        if img.mode in ("I;16", "I;16L", "I;16B", "I;16N"):
            arr = np.asarray(img, dtype=np.float32)
            scaled = np.clip(arr / 257.0, 0, 255).astype(np.uint8)
            return np.dstack([scaled, scaled, scaled])
        return np.asarray(img.convert("RGB"))
