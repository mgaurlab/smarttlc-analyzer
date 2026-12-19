"""Application constants and the shared rich console."""
from __future__ import annotations

from rich.console import Console

APP_NAME, VERSION = "SmartTLC Analyzer", "0.4.3"


PROJECT_EXT = ".tlcproj"


IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


console = Console()
