"""Phase 4: spot detection and measurement (no Qt)."""
from __future__ import annotations

import cv2
import numpy as np

from .lanes import line_y

def smooth(signal):
    return cv2.GaussianBlur(signal.reshape(-1, 1), (0, 0), sigmaX=1, sigmaY=5).ravel()


def walk_bounds(sm, i, rf):
    """Spot edges: walk down from the apex to a minimum or 10 % of its height."""
    floor, low, high = 0.1 * sm[i], i, i
    while low > 0 and sm[low - 1] <= sm[low] and sm[low - 1] > floor:
        low -= 1
    while high < len(sm) - 1 and sm[high + 1] <= sm[high] and sm[high + 1] > floor:
        high += 1
    return float(rf[low]), float(rf[high])


def find_spots(rf, signal, window, k):
    """Peaks inside the Rf window taller than k x noise (and at least 2 units)."""
    sm = smooth(signal)
    inside = (rf >= window[0]) & (rf <= window[1])
    if inside.sum() < 20:
        return []
    noise = 1.4826 * np.median(np.abs(sm[inside] - np.median(sm[inside])))
    limit = max(k * noise, 2.0)
    peaks = [i for i in range(1, len(sm) - 1) if inside[i] and sm[i] >= limit
             and sm[i] >= sm[i - 1] and sm[i] > sm[i + 1]]
    kept = []
    for i in sorted(peaks, key=lambda i: -sm[i]):       # tallest first, 0.03 apart
        if all(abs(rf[i] - rf[j]) >= 0.03 for j in kept):
            kept.append(i)
    return [walk_bounds(sm, i, rf) for i in sorted(kept)]


def spot_values(rf, signal, rows, spot, background):
    """Apex and centroid Rf, height, area, mean RGB and difference from background."""
    mask = (rf >= spot["rf_min"]) & (rf <= spot["rf_max"])
    if mask.sum() < 3:
        return None
    seg, r = np.clip(signal[mask], 0, None), rf[mask]
    rgb = rows[mask].mean(axis=0)
    return {"rf": float(r[np.argmax(seg)]), "height": float(seg.max()),
            "centroid": float((seg * r).sum() / seg.sum()) if seg.sum() else float(r[0]),
            "area": float(np.sum((seg[1:] + seg[:-1]) * np.diff(r)) / 2),
            "rgb": rgb, "delta": rgb - background}


def lane_point(lane, origin, front, rf_value):
    (tx, ty), (bx, by) = lane["top"], lane["bottom"]
    x = (tx + bx) / 2
    for _ in range(3):
        start = line_y(origin, x)
        y = start + rf_value * (line_y(front, x) - start)
        x = bx + (tx - bx) * (y - by) / (ty - by)
    return float(x), float(y)
