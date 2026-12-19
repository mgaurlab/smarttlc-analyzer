import numpy as np

from smarttlc.imaging import flatten_light, straighten
from smarttlc.lanes import applied_mass, lane_profile
from smarttlc.project import Project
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
        window = rf > 0.03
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
