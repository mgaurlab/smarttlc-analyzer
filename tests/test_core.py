import numpy as np

from smarttlc.imaging import flatten_light, straighten
from smarttlc.lanes import applied_mass, lane_profile
from smarttlc.project import Project
from smarttlc.quant import quantify_project
from smarttlc.spots import find_spots, spot_values


def test_straighten_gives_plate_shape(color):
    assert abs(color.shape[1] - 828) < 20 and abs(color.shape[0] - 2309) < 40


def test_straighten_rejects_bad_corners():
    import pytest
    with pytest.raises(ValueError):
        straighten(np.zeros((100, 100, 3), np.uint8), [[0, 0], [5, 0], [5, 5], [0, 5]])


def test_flatten_keeps_channel_balance_unless_neutral():
    y, x = np.mgrid[0:300, 0:300]
    img = np.dstack([0 * x + 20, 180 + x / 6, 60 + 0 * x]).astype(np.uint8)
    kept = np.median(flatten_light(img, "dark", 20), axis=(0, 1))
    neutral = np.median(flatten_light(img, "dark", 20, neutral=True), axis=(0, 1))
    assert abs(kept[1] - 180) < 40 and kept[0] < 40          # colours preserved
    assert np.ptp(neutral) < 10                              # grey background


def test_main_spot_rf_on_test_plate(project, color):
    for lane in project.lanes:
        rf, signal = lane_profile(color, lane, project.origin, project.front,
                                  "green", "dark", True)
        window = (rf > 0.08) & (rf < 0.11)
        assert abs(rf[window][np.argmax(signal[window])] - 0.09) < 0.02


def test_applied_mass():
    assert abs(applied_mass({"amount": 2, "unit": "mg/mL", "volume": 5}) - 10) < 1e-9
    assert abs(applied_mass({"amount": 2, "unit": "µg/mL", "volume": 5}) - 0.01) < 1e-9
    assert applied_mass({"amount": 500, "unit": "ng", "volume": None}) == 0.5
    assert applied_mass({"amount": 2, "unit": "mg/mL", "volume": None}) is None


def synthetic():
    rf = np.arange(-0.04, 1.0, 0.001)
    signal = 40 * np.exp(-((rf - 0.2) / 0.02) ** 2 / 2) + 12 * np.exp(-((rf - 0.6) / 0.02) ** 2 / 2)
    return rf, signal + np.random.default_rng(0).normal(0, 0.4, len(rf))


def test_find_spots_and_area():
    rf, signal = synthetic()
    spots = find_spots(rf, signal, [0.03, 0.97], 6)
    assert len(spots) == 2
    rgb = np.zeros((len(rf), 3))
    values = spot_values(rf, signal, rgb, {"rf_min": spots[0][0], "rf_max": spots[0][1]}, np.zeros(3))
    assert abs(values["rf"] - 0.2) < 0.01
    assert abs(values["area"] - 40 * 0.02 * np.sqrt(2 * np.pi)) < 0.2


def test_quantised_noise_is_not_a_spot():
    rf = np.arange(-0.04, 1.0, 0.001)
    noise = np.random.default_rng(1).integers(0, 2, len(rf)).astype(float)
    assert find_spots(rf, noise, [0.03, 0.97], 6) == []


def test_project_round_trip(tmp_path, project):
    target = tmp_path / "copy.tlcproj"
    project.save(target)
    loaded = Project.load(target)
    assert loaded.lanes == project.lanes and loaded.spots == project.spots
    assert loaded.image_path == project.image_path


def test_quantify_sample_project_schema(project, color):
    out = quantify_project(color, project, metric=project.quant_metric,
                           rf_tol=project.rf_tolerance, exclude_origin=project.exclude_origin)
    assert len(out["rows"]) == len(project.spots)
    assert {r["lane"] for r in out["rows"]} == {"Std-1", "Sample-1"}
    assert out["fit"] is None
    lane_by_id = {l["id"]: l for l in project.lanes}
    for spot, row in zip(project.spots, out["rows"]):
        rf, signal = lane_profile(color, lane_by_id[spot["lane"]], project.origin,
                                  project.front, project.densito_channel, project.polarity, True)
        expected = spot_values(rf, signal, np.zeros((len(rf), 3)), spot, np.zeros(3))
        assert abs(row["rf"] - expected["rf"]) < 1e-3
        assert abs(row["peak_height"] - expected["height"]) < 1e-2
        assert abs(row["peak_area"] - expected["area"]) < 1e-3


def test_quantify_calibration_and_origin_exclusion(monkeypatch):
    import smarttlc.quant as quant_mod

    rf = np.arange(0.0, 1.0, 0.001)
    def gauss(center, amp):
        return amp * np.exp(-((rf - center) / 0.02) ** 2 / 2)

    profiles = {
        1: (rf, gauss(0.02, 80.0) + gauss(0.50, 10.0)),   # Std-1: 1 µg, origin + analyte
        2: (rf, gauss(0.50, 20.0)),                        # Std-2: 2 µg
        3: (rf, gauss(0.50, 30.0)),                        # Std-3: 3 µg
        4: (rf, gauss(0.02, 50.0) + gauss(0.50, 25.0)),   # Sample-1: vol 5 µL -> 2.5 µg, 0.5 mg/mL
    }
    monkeypatch.setattr(quant_mod, "lane_profile",
                        lambda _img, lane, *_a, **_k: profiles[lane["id"]])

    proj = Project(
        origin=[[0, 100], [100, 100]],
        front=[[0, 0], [100, 0]],
        lanes=[
            {"id": 1, "name": "Std-1", "role": "control", "amount": 1.0, "unit": "µg", "volume": None},
            {"id": 2, "name": "Std-2", "role": "control", "amount": 2.0, "unit": "µg", "volume": None},
            {"id": 3, "name": "Std-3", "role": "control", "amount": 3.0, "unit": "µg", "volume": None},
            {"id": 4, "name": "Sample-1", "role": "test", "amount": None, "unit": "µg/mL", "volume": 5.0},
        ],
        spots=[
            {"lane": 1, "rf_min": 0.00, "rf_max": 0.04, "source": "auto"},
            {"lane": 1, "rf_min": 0.44, "rf_max": 0.56, "source": "auto"},
            {"lane": 2, "rf_min": 0.44, "rf_max": 0.56, "source": "auto"},
            {"lane": 3, "rf_min": 0.44, "rf_max": 0.56, "source": "auto"},
            {"lane": 4, "rf_min": 0.00, "rf_max": 0.04, "source": "auto"},
            {"lane": 4, "rf_min": 0.44, "rf_max": 0.56, "source": "auto"},
        ],
    )

    out = quant_mod.quantify_project(None, proj, metric="area", rf_tol=0.04, exclude_origin=True)
    assert out["fit"] is not None
    assert out["fit"].n_points == 3
    assert out["fit"].r2 > 0.9999
    assert abs(out["anchor_rf"] - 0.50) < 0.01
    assert [p["lane"] for p in out["control_points"]] == ["Std-1", "Std-2", "Std-3"]
    sample_origin = [r for r in out["rows"] if r["lane"] == "Sample-1" and r["origin_flag"]][0]
    sample_main = [r for r in out["rows"] if r["lane"] == "Sample-1" and not r["origin_flag"]][0]
    assert sample_origin["est_ug"] is None
    assert abs(sample_main["est_ug"] - 2.5) < 0.01
    assert abs(sample_main["est_mg_ml"] - 0.5) < 0.01


def test_export_csv_and_xlsx(tmp_path, project, color):
    import csv
    from smarttlc.export import RESULTS_HEADERS, build_report_data, export_csv, export_xlsx, validate_xlsx

    report = build_report_data(color, project, notes="Batch A <test> & check")
    assert len(report["spots"]) == len(project.spots)
    assert len(report["lanes"]) == len(project.lanes)

    csv_path = export_csv(tmp_path / "results.csv", report)
    with csv_path.open("r", encoding="utf-8-sig") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == RESULTS_HEADERS
    assert len(rows) == len(project.spots) + 1
    assert {r[0] for r in rows[1:]} == {"Std-1", "Sample-1"}

    xlsx_path = export_xlsx(tmp_path / "report.xlsx", report)
    assert validate_xlsx(xlsx_path) == ["Results", "Lanes", "Summary"]

    # Column picker filters exported CSV cleanly
    sub_csv = export_csv(tmp_path / "sub.csv", report, columns=["Lane", "Rf", "% Area"])
    with sub_csv.open("r", encoding="utf-8-sig") as fh:
        sub_rows = list(csv.reader(fh))
    assert sub_rows[0] == ["Lane", "Rf", "% Area"]


def test_curved_lane_center_and_16bit_tiff(tmp_path):
    from PIL import Image
    from smarttlc.lanes import lane_center_x
    from smarttlc.project import compute_sha256, read_image

    lane = {"top": [100, 100], "bottom": [100, 500], "bends": [[140, 300]], "width": 20}
    assert abs(float(lane_center_x(lane, 300)) - 140.0) < 1e-6
    assert abs(float(lane_center_x(lane, 200)) - 120.0) < 1e-6

    arr16 = np.full((32, 32), 32896, dtype=np.uint16)  # ~128 in 8-bit
    tiff_path = tmp_path / "plate16.tif"
    Image.fromarray(arr16).save(tiff_path)
    loaded = read_image(str(tiff_path))
    assert loaded.dtype == np.uint8 and loaded.shape == (32, 32, 3)
    assert abs(int(loaded[16, 16, 0]) - 128) <= 1
    assert len(compute_sha256(tiff_path)) == 64


def test_peak_shape_pct_area_norm_and_models(monkeypatch):
    import smarttlc.quant as quant_mod
    from smarttlc.spots import estimate_noise, spot_values

    rf = np.arange(0.0, 1.0, 0.001)
    def gauss(center, amp, sigma=0.02):
        return amp * np.exp(-((rf - center) / sigma) ** 2 / 2)

    sig = gauss(0.50, 100.0, 0.02)
    vals = spot_values(rf, sig, np.zeros((len(rf), 3)),
                       {"rf_min": 0.40, "rf_max": 0.60}, np.zeros(3),
                       baseline_mode="local", noise=estimate_noise(np.zeros(20)) + 2.0)
    expected_fwhm = 2.3548 * 0.02
    assert abs(vals["fwhm"] - expected_fwhm) < 0.004
    assert abs(vals["tailing"] - 1.0) < 0.08
    assert abs(vals["snr"] - 50.0) < 0.5

    # Quadratic calibration + replicate %RSD + extrapolation + Norm % + % Area
    profiles = {
        1: (rf, gauss(0.50, 10.0)),   # 1 µg
        2: (rf, gauss(0.50, 11.0)),   # 1 µg replicate
        3: (rf, gauss(0.50, 32.0)),   # 2 µg
        4: (rf, gauss(0.50, 66.0)),   # 3 µg
        5: (rf, gauss(0.25, 20.0) + gauss(0.50, 100.0)),  # test: extrapolated at 0.50
    }
    monkeypatch.setattr(quant_mod, "lane_profile",
                        lambda _img, lane, *_a, **_k: profiles[lane["id"]])
    proj = Project(
        origin=[[0, 100], [100, 100]],
        front=[[0, 0], [100, 0]],
        lanes=[
            {"id": 1, "name": "S1a", "role": "control", "amount": 1.0, "unit": "µg", "volume": None},
            {"id": 2, "name": "S1b", "role": "control", "amount": 1.0, "unit": "µg", "volume": None},
            {"id": 3, "name": "S2", "role": "control", "amount": 2.0, "unit": "µg", "volume": None},
            {"id": 4, "name": "S3", "role": "control", "amount": 3.0, "unit": "µg", "volume": None},
            {"id": 5, "name": "T1", "role": "test", "amount": None, "unit": "µg/mL", "volume": 5.0},
        ],
        spots=[
            {"lane": 1, "rf_min": 0.42, "rf_max": 0.58, "source": "auto", "name": "Std"},
            {"lane": 2, "rf_min": 0.42, "rf_max": 0.58, "source": "auto", "name": "Std"},
            {"lane": 3, "rf_min": 0.42, "rf_max": 0.58, "source": "auto", "name": "Std"},
            {"lane": 4, "rf_min": 0.42, "rf_max": 0.58, "source": "auto", "name": "Std"},
            {"lane": 5, "rf_min": 0.17, "rf_max": 0.33, "source": "auto", "name": "A"},
            {"lane": 5, "rf_min": 0.42, "rf_max": 0.58, "source": "auto", "name": "B"},
        ],
        norm_ref_spot={"lane_id": 5, "rf_min": 0.42, "rf_max": 0.58},
    )
    out = quant_mod.quantify_project(None, proj, metric="area", model="quadratic")
    assert out["fit"] is not None and out["fit"].model == "quadratic"
    assert out["fit"].r2 > 0.99
    assert 1.0 in out["fit"].rsd_by_mass and out["fit"].rsd_by_mass[1.0] > 0
    t_rows = [r for r in out["rows"] if r["lane"] == "T1"]
    assert abs(sum(r["pct_area"] for r in t_rows) - 100.0) < 0.1
    b_row = [r for r in t_rows if r["name"] == "B"][0]
    assert b_row["extrapolated"] is True
    assert b_row["is_ref"] is True and abs(b_row["norm_pct"] - 100.0) < 0.1

    out_zero = quant_mod.quantify_project(None, proj, metric="area", model="linear_zero")
    assert out_zero["fit"] is not None and out_zero["fit"].intercept == 0.0
