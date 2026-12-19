"""Phase 3: reference lines, lane geometry and densitogram profiles."""
from __future__ import annotations

import cv2
import numpy as np

UNITS = ["µg/mL", "mg/mL", "ppm", "µg", "ng"]      # ppm is treated as µg/mL


def line_y(line, x):
    (x1, y1), (x2, y2) = line
    return y1 + (y2 - y1) * (x - x1) / ((x2 - x1) or 1.0)


def applied_mass(lane: dict) -> float | None:
    """Spotted amount in µg, or None if the entries are incomplete."""
    amount, volume, unit = lane.get("amount"), lane.get("volume"), lane.get("unit")
    if amount is None or unit in ("µg", "ng"):
        return amount / 1000 if amount is not None and unit == "ng" else amount
    if volume is None:
        return None
    return amount * volume / (1 if unit == "mg/mL" else 1000)


def lane_rf(lane, origin, front):
    """Rf samples (step 0.001) between the two lane ends, or None if invalid."""
    (tx, ty), (bx, by) = lane["top"], lane["bottom"]

    def rf_of(x, y):
        start = line_y(origin, x)
        return (start - y) / (start - line_y(front, x))

    if line_y(origin, bx) - line_y(front, bx) < 20 or by - ty < 20:
        return None
    low, high = rf_of(bx, by), rf_of(tx, ty)
    return np.arange(low, high, 0.001) if high - low >= 0.02 else None


def lane_grid(lane, origin, front, rf):
    """Pixel coordinates of every (Rf, column) sample of a tilted lane."""
    (tx, ty), (bx, by) = lane["top"], lane["bottom"]
    offsets = np.arange(-lane["width"] / 2, lane["width"] / 2 + 1)
    x = bx + np.tile(offsets, (len(rf), 1))
    for _ in range(3):              # settle x on the tilted axis at each Rf
        start = line_y(origin, x)
        y = start + rf[:, None] * (line_y(front, x) - start)
        x = bx + (tx - bx) * (y - by) / (ty - by) + offsets
    return x.astype(np.float32), y.astype(np.float32)


def lane_profile(img, lane, origin, front, channel, polarity, baseline):
    """Median across a (possibly tilted) lane, only between its two ends."""
    rf = lane_rf(lane, origin, front)
    if rf is None:
        return None
    x, y = lane_grid(lane, origin, front, rf)
    if channel == "gray":
        plane = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    else:
        plane = img[..., ["red", "green", "blue"].index(channel)]
    samples = cv2.remap(plane.astype(np.float32), x, y, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
    signal = np.median(samples, axis=1).astype(np.float32)
    if polarity == "dark":
        signal = 255 - signal
    if baseline:                            # rolling window of 0.2 Rf
        signal = signal - cv2.morphologyEx(
            signal.reshape(-1, 1), cv2.MORPH_OPEN, np.ones((201, 1), np.uint8)).ravel()
    return rf, signal


def lane_rgb_rows(img, lane, origin, front, rf):
    """Mean R, G, B across the lane at every Rf sample (ImageJ-style readout)."""
    x, y = lane_grid(lane, origin, front, rf)
    return np.stack([cv2.remap(img[..., c].astype(np.float32), x, y, cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE).mean(axis=1)
                     for c in range(3)], axis=1)
