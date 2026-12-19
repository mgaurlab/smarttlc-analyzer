"""Phase 4: spot detection and measurement (no Qt)."""
from __future__ import annotations

import cv2
import numpy as np

from .lanes import lane_center_x, line_y


def smooth(signal):
    return cv2.GaussianBlur(signal.reshape(-1, 1), (0, 0), sigmaX=1, sigmaY=5).ravel()


def estimate_noise(values: np.ndarray) -> float:
    """Robust MAD noise estimate."""
    if len(values) < 5:
        return 0.0
    med = float(np.median(values))
    return float(1.4826 * np.median(np.abs(values - med)))


def _crossing_width(r: np.ndarray, seg: np.ndarray, apex_idx: int, frac: float):
    """Return (left_x, right_x) where peak crosses frac * height around apex."""
    level = float(seg[apex_idx]) * frac
    if level <= 0 or len(r) < 3:
        return None
    left = float(r[0])
    for i in range(apex_idx, 0, -1):
        if seg[i - 1] <= level <= seg[i]:
            dv = seg[i] - seg[i - 1]
            left = float(r[i - 1] + (level - seg[i - 1]) / dv * (r[i] - r[i - 1])) if dv else float(r[i])
            break
    right = float(r[-1])
    for i in range(apex_idx, len(r) - 1):
        if seg[i + 1] <= level <= seg[i]:
            dv = seg[i] - seg[i + 1]
            right = float(r[i] + (seg[i] - level) / dv * (r[i + 1] - r[i])) if dv else float(r[i])
            break
    return left, right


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
    noise = estimate_noise(sm[inside])
    limit = max(k * noise, 2.0)
    peaks = [i for i in range(1, len(sm) - 1) if inside[i] and sm[i] >= limit
             and sm[i] >= sm[i - 1] and sm[i] > sm[i + 1]]
    kept = []
    for i in sorted(peaks, key=lambda i: -sm[i]):       # tallest first, 0.03 apart
        if all(abs(rf[i] - rf[j]) >= 0.03 for j in kept):
            kept.append(i)
    return [walk_bounds(sm, i, rf) for i in sorted(kept)]


def spot_segment(rf, signal, rf_min: float, rf_max: float, baseline_mode: str = "rolling"):
    """Return (r_sub, corrected_signal) for a spot band."""
    mask = (rf >= rf_min) & (rf <= rf_max)
    if mask.sum() < 3:
        return None
    r = rf[mask]
    seg = np.clip(signal[mask], 0.0, None)
    if baseline_mode == "local":
        foot = np.linspace(seg[0], seg[-1], len(seg))
        seg = np.clip(seg - foot, 0.0, None)
    return r, seg


def spot_values(rf, signal, rows, spot, background,
                baseline_mode: str = "rolling", noise: float | None = None):
    """Apex/centroid Rf, height, area, FWHM, tailing, S/N, mean RGB and ΔRGB."""
    res = spot_segment(rf, signal, spot["rf_min"], spot["rf_max"], baseline_mode)
    if res is None:
        return None
    r, seg = res
    mask = (rf >= spot["rf_min"]) & (rf <= spot["rf_max"])
    apex_idx = int(np.argmax(seg))
    apex_rf = float(r[apex_idx])
    height = float(seg[apex_idx])
    rgb = rows[mask].mean(axis=0)

    half = _crossing_width(r, seg, apex_idx, 0.5)
    fwhm = float(half[1] - half[0]) if half is not None else None
    w05 = _crossing_width(r, seg, apex_idx, 0.05)
    tailing = None
    if w05 is not None and apex_rf > w05[0]:
        front_half = apex_rf - w05[0]
        if front_half > 1e-6:
            tailing = float((w05[1] - w05[0]) / (2.0 * front_half))
    snr = float(height / noise) if noise is not None and noise > 1e-6 else None

    return {"rf": apex_rf, "height": height,
            "centroid": float((seg * r).sum() / seg.sum()) if seg.sum() else float(r[0]),
            "area": float(np.sum((seg[1:] + seg[:-1]) * np.diff(r)) / 2),
            "fwhm": fwhm, "tailing": tailing, "snr": snr,
            "rgb": rgb, "delta": rgb - background}


def lane_point(lane, origin, front, rf_value):
    (tx, ty), (bx, by) = lane["top"], lane["bottom"]
    x = (tx + bx) / 2
    for _ in range(3):
        start = line_y(origin, x)
        y = start + rf_value * (line_y(front, x) - start)
        x = float(lane_center_x(lane, y))
    return float(x), float(y)
