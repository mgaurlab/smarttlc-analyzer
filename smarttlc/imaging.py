"""Phase 2: crop, straighten, channel selection and illumination correction."""
from __future__ import annotations

import cv2
import numpy as np

from .project import Project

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
