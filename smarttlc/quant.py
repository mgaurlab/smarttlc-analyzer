"""Phase 5: peak quantification, % area, normalisation, and calibration curves."""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from .lanes import applied_mass, lane_profile
from .spots import estimate_noise, smooth, spot_values


@dataclass
class CalibrationFit:
    slope: float
    intercept: float
    r2: float
    n_points: int
    unit: str = "µg"
    model: str = "linear"                  # "linear", "linear_zero", "quadratic"
    coeffs: tuple[float, ...] = ()         # highest degree first (np.polyval)
    x_min: float = 0.0
    x_max: float = 0.0
    y_min: float = 0.0
    y_max: float = 0.0
    rsd_by_mass: dict[float, float] = field(default_factory=dict)

    def eval_response(self, mass: float) -> float:
        if self.coeffs:
            return float(np.polyval(self.coeffs, mass))
        return float(self.slope * mass + self.intercept)

    def equation_text(self) -> str:
        if self.model == "quadratic" and len(self.coeffs) == 3:
            a, b, c = self.coeffs
            return f"y = {a:.3g}x² + {b:.3g}x + {c:.3g}"
        if self.model == "linear_zero":
            return f"y = {self.slope:.4g}x"
        return f"y = {self.slope:.4g}x + {self.intercept:.4g}"

    def is_extrapolated(self, response: float) -> bool:
        eps = 1e-9
        return response < self.y_min - eps or response > self.y_max + eps

    def predict_mass(self, response: float) -> float | None:
        if self.model == "quadratic" and len(self.coeffs) == 3:
            a, b, c = self.coeffs
            if abs(a) < 1e-12:
                return None if abs(b) < 1e-12 else float((response - c) / b)
            disc = b * b - 4.0 * a * (c - response)
            if disc < 0:
                return None
            sqrt_d = float(np.sqrt(disc))
            roots = [(-b + sqrt_d) / (2.0 * a), (-b - sqrt_d) / (2.0 * a)]
            center = 0.5 * (self.x_min + self.x_max)
            return float(min(roots, key=lambda r: abs(r - center)))
        if self.slope == 0:
            return None
        return float((response - self.intercept) / self.slope)


def spot_metrics(
    img,
    lane: dict,
    origin,
    front,
    spot: dict,
    channel: str,
    polarity: str,
    baseline: bool = True,
    profile: tuple[np.ndarray, np.ndarray] | None = None,
    baseline_radius: int = 201,
    baseline_mode: str = "rolling",
    noise: float | None = None,
) -> dict:
    """Compute apex Rf, peak height, area, FWHM, tailing and S/N between bounds."""
    lo = float(spot["rf_min"])
    hi = float(spot["rf_max"])
    res = profile if profile is not None else lane_profile(
        img, lane, origin, front, channel, polarity, baseline,
        baseline_radius=baseline_radius,
    )
    if res is None:
        rf_center = (lo + hi) / 2.0
        return {
            **spot,
            "lane_id": spot.get("lane"),
            "lane": lane.get("name", ""),
            "name": spot.get("name", ""),
            "rf": round(rf_center, 4),
            "rf_min": round(lo, 4),
            "rf_max": round(hi, 4),
            "peak_height": 0.0,
            "peak_area": 0.0,
            "fwhm": None,
            "tailing": None,
            "snr": None,
            "origin_flag": rf_center < 0.05,
        }

    rf, signal = res
    dummy_rows = np.zeros((len(rf), 3), dtype=np.float32)
    vals = spot_values(
        rf, signal, dummy_rows, {"rf_min": lo, "rf_max": hi},
        np.zeros(3, dtype=np.float32), baseline_mode=baseline_mode, noise=noise,
    )
    if vals is None:
        rf_center = (lo + hi) / 2.0
        peak_height = float(max(np.interp(rf_center, rf, signal), 0.0))
        peak_area = 0.0
        fwhm = tailing = snr = None
    else:
        rf_center = vals["rf"]
        peak_height = vals["height"]
        peak_area = vals["area"]
        fwhm = vals["fwhm"]
        tailing = vals["tailing"]
        snr = vals["snr"]

    return {
        **spot,
        "lane_id": spot.get("lane"),
        "lane": lane.get("name", ""),
        "name": spot.get("name", ""),
        "rf": round(rf_center, 4),
        "rf_min": round(lo, 4),
        "rf_max": round(hi, 4),
        "peak_height": round(peak_height, 3),
        "peak_area": round(peak_area, 4),
        "fwhm": None if fwhm is None else round(fwhm, 4),
        "tailing": None if tailing is None else round(tailing, 3),
        "snr": None if snr is None else round(snr, 1),
        "origin_flag": rf_center < 0.05,
    }


def _compute_rsd_by_mass(masses: np.ndarray, responses: np.ndarray) -> dict[float, float]:
    groups: dict[float, list[float]] = {}
    for m, y in zip(masses, responses):
        key = round(float(m), 6)
        groups.setdefault(key, []).append(float(y))
    rsd: dict[float, float] = {}
    for key, vals in groups.items():
        if len(vals) >= 2:
            mean = float(np.mean(vals))
            if abs(mean) > 1e-12:
                rsd[key] = round(float(np.std(vals, ddof=1) / mean * 100.0), 2)
    return rsd


def fit_calibration(
    controls: list[tuple[float, float]],
    unit: str = "µg",
    model: str = "linear",
) -> CalibrationFit | None:
    """Fit standard curve: linear, linear through origin, or quadratic."""
    if len(controls) < 2:
        return None
    masses = np.asarray([m for m, _ in controls], dtype=np.float64)
    responses = np.asarray([y for _, y in controls], dtype=np.float64)
    unique_x = len(np.unique(np.round(masses, 8)))
    if unique_x < 2:
        return None

    if model == "quadratic":
        if unique_x < 3 or len(controls) < 3:
            return None
        coeffs = tuple(float(c) for c in np.polyfit(masses, responses, 2))
        pred = np.polyval(coeffs, masses)
        slope, intercept = coeffs[1], coeffs[2]
    elif model == "linear_zero":
        denom = float(np.sum(masses * masses))
        if denom <= 0:
            return None
        slope = float(np.sum(masses * responses) / denom)
        intercept = 0.0
        coeffs = (slope, 0.0)
        pred = slope * masses
    else:
        model = "linear"
        slope, intercept = np.polyfit(masses, responses, 1)
        coeffs = (float(slope), float(intercept))
        pred = slope * masses + intercept

    ss_res = float(np.sum((responses - pred) ** 2))
    ss_tot = float(np.sum((responses - np.mean(responses)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    return CalibrationFit(
        slope=float(slope),
        intercept=float(intercept),
        r2=float(r2),
        n_points=len(controls),
        unit=unit,
        model=model,
        coeffs=coeffs,
        x_min=float(np.min(masses)),
        x_max=float(np.max(masses)),
        y_min=float(np.min(responses)),
        y_max=float(np.max(responses)),
        rsd_by_mass=_compute_rsd_by_mass(masses, responses),
    )


def match_standard_spot(spots: list[dict], lane_id, target_rf: float, tol: float = 0.04) -> dict | None:
    candidates = [
        s for s in spots
        if s.get("lane_id", s.get("lane")) == lane_id and abs(float(s["rf"]) - target_rf) <= tol
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda s: abs(float(s["rf"]) - target_rf))


def _spot_key(lane_id, rf_min: float, rf_max: float) -> tuple:
    return (lane_id, round(float(rf_min), 4), round(float(rf_max), 4))


def quantify_project(
    color_img,
    project,
    metric: str = "area",
    rf_tol: float = 0.04,
    exclude_origin: bool = True,
    model: str | None = None,
    baseline_radius: int | None = None,
    baseline_mode: str | None = None,
    norm_ref_spot: dict | None = None,
) -> dict:
    """Compute per-spot metrics, % area, normalisation, calibration & estimates."""
    origin, front = project.origin, project.front
    lane_by_id = {l["id"]: l for l in project.lanes}
    metric_key = "peak_area" if metric == "area" else "peak_height"
    cal_model = model if model is not None else getattr(project, "cal_model", "linear")
    rad = int(baseline_radius if baseline_radius is not None else getattr(project, "baseline_radius", 201))
    bmode = baseline_mode if baseline_mode is not None else getattr(project, "baseline_mode", "rolling")
    ref_spec = norm_ref_spot if norm_ref_spot is not None else getattr(project, "norm_ref_spot", None)

    profiles = {}
    noises = {}
    if origin and front:
        for lane in project.lanes:
            prof = lane_profile(
                color_img,
                lane,
                origin,
                front,
                project.densito_channel,
                project.polarity,
                baseline=True,
                baseline_radius=rad,
            )
            profiles[lane["id"]] = prof
            if prof is not None:
                rf_arr, sig_arr = prof
                sm = smooth(sig_arr)
                inside = (rf_arr >= project.rf_window[0]) & (rf_arr <= project.rf_window[1])
                noises[lane["id"]] = estimate_noise(sm[inside]) if inside.sum() >= 10 else estimate_noise(sm)

    enriched = []
    for spot in project.spots:
        lane_id = spot.get("lane")
        lane = lane_by_id.get(lane_id)
        if lane is None or not (origin and front):
            rf_center = (float(spot["rf_min"]) + float(spot["rf_max"])) / 2.0
            enriched.append({
                **spot,
                "lane_id": lane_id,
                "lane": lane["name"] if lane else str(lane_id),
                "name": spot.get("name", ""),
                "rf": round(rf_center, 4),
                "peak_height": 0.0,
                "peak_area": 0.0,
                "fwhm": None,
                "tailing": None,
                "snr": None,
                "origin_flag": rf_center < 0.05,
            })
            continue
        enriched.append(
            spot_metrics(
                color_img,
                lane,
                origin,
                front,
                spot,
                project.densito_channel,
                project.polarity,
                baseline=True,
                profile=profiles.get(lane_id),
                baseline_radius=rad,
                baseline_mode=bmode,
                noise=noises.get(lane_id),
            )
        )

    # % Area within each lane (ImageJ-style relative peak area)
    total_area_by_lane: dict = {}
    for s in enriched:
        lid = s.get("lane_id")
        total_area_by_lane[lid] = total_area_by_lane.get(lid, 0.0) + max(float(s["peak_area"]), 0.0)

    # Optional reference spot for Phoretix 1D normalisation (Norm %)
    ref_value = None
    ref_key = None
    if ref_spec:
        ref_key = _spot_key(ref_spec.get("lane_id"), ref_spec.get("rf_min", 0), ref_spec.get("rf_max", 0))
        for s in enriched:
            if _spot_key(s.get("lane_id"), s["rf_min"], s["rf_max"]) == ref_key:
                val = float(s[metric_key])
                ref_value = val if val > 0 else None
                break

    control_lanes = [l for l in project.lanes if l.get("role") == "control"]
    pairs: list[tuple[float, float]] = []
    control_points: list[dict] = []
    anchor_rf: float | None = None

    for lane in control_lanes:
        mass = applied_mass(lane)
        lane_spots = [
            s for s in enriched
            if s.get("lane_id") == lane["id"] and not (exclude_origin and s.get("origin_flag"))
        ]
        if mass is None or not lane_spots:
            continue
        if anchor_rf is None:
            best = max(lane_spots, key=lambda s: s[metric_key])
            anchor_rf = float(best["rf"])
        else:
            best = match_standard_spot(lane_spots, lane["id"], anchor_rf, tol=rf_tol)
        if best is not None:
            response = float(best[metric_key])
            pairs.append((float(mass), response))
            control_points.append({
                "lane_id": lane["id"],
                "lane": lane["name"],
                "mass": float(mass),
                "rf": float(best["rf"]),
                "response": response,
            })

    fit = fit_calibration(pairs, unit="µg", model=cal_model)
    rows = []
    for s in enriched:
        lid = s.get("lane_id")
        lane = lane_by_id.get(lid, {})
        role = lane.get("role", "test")
        response = float(s[metric_key])
        total_area = total_area_by_lane.get(lid, 0.0)
        pct_area = (100.0 * max(float(s["peak_area"]), 0.0) / total_area) if total_area > 0 else 0.0
        norm_pct = (100.0 * response / ref_value) if ref_value else None

        est_ug = None
        extrapolated = False
        if role == "test" and fit is not None and not (exclude_origin and s.get("origin_flag")):
            est_ug = fit.predict_mass(response)
            extrapolated = fit.is_extrapolated(response)
        est_conc = None
        vol = lane.get("volume")
        if est_ug is not None and vol:
            est_conc = est_ug / float(vol)  # µg / µL == mg / mL
        is_ref = ref_key is not None and _spot_key(lid, s["rf_min"], s["rf_max"]) == ref_key
        rows.append({
            **s,
            "role": role,
            "pct_area": round(pct_area, 2),
            "norm_pct": None if norm_pct is None else round(norm_pct, 1),
            "is_ref": is_ref,
            "est_ug": None if est_ug is None else round(est_ug, 4),
            "est_mg_ml": None if est_conc is None else round(est_conc, 4),
            "extrapolated": extrapolated,
        })

    return {
        "metric": metric,
        "model": cal_model,
        "anchor_rf": anchor_rf,
        "fit": fit,
        "control_points": control_points,
        "rows": rows,
    }
