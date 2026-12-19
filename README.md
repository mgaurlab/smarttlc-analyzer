# SmartTLC Analyzer

Open-source desktop application for Thin-Layer Chromatography (TLC) plate image analysis, densitometry, and quantification in Python.

## Features

- **Image Preparation:** Open or drag-and-drop plate photos; non-destructive rotation, four-corner perspective cropping/straightening, channel selection (`color`, `gray`, `red`, `green`, `blue`), and morphological uneven-illumination correction with a live background-window preview.
- **View-Only Inspection:** Neutral background, invert, and black/white contrast adjustments with auto-contrast—strictly display-only so underlying analysis pixel data remains untouched.
- **Lanes & Live Densitograms:** Two-point draggable origin and solvent-front lines (supporting tilted plates), multi-lane management with tilt/width handles, sample/control metadata (`amount`, `unit`, `volume`, applied `µg`), live median densitograms against $R_f$, and an $R_f$ region selector with mean RGB readouts.
- **Spot Detection & Editing:** Prominence-based peak detection with edge-artifact filtering, clickable/draggable spot markers synced between plate canvas and densitogram, manual click-to-add/delete editing, and per-spot $R_f$, height, area, and RGB intensity measurements.
- **Rf Matching, Calibration & Quantification:** Control-to-test $R_f$ matching with configurable tolerance, origin-zone exclusion (`Rf < 0.05`), ordinary least-squares calibration curves (`slope`, `intercept`, $R^2$) using peak area (default) or peak height, and estimated test amounts/concentrations.
- **Exports & Reporting:** Export annotated plate images (`PNG`), densitogram plots (`PNG`), tabular results (`CSV` / Excel), and summary reports (`PDF`).
- **Project Persistence:** Everything—geometry, lanes, metadata, spots, and quantification parameters—is saved reproducibly in a relative-path `.tlcproj` file.

## Install (Ubuntu / Debian)

```bash
sudo apt install python3-venv libxcb-cursor0
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_smarttlc.py
```
## Check installed dependency versions:
```bash
python run_smarttlc.py --check
```

## Open the bundled demo project directly:
```bash
python run_smarttlc.py test_data/uv254_plate.tlcproj
```

## What it does

Open or drag in a plate photo; crop and straighten it by four corners; choose a channel and correct uneven
illumination; adjust a view-only display (neutral background, invert, contrast); place tilted origin and
solvent-front lines and lanes; see live densitograms; detect spots, edit their bounds, and read Rf, height,
area and RGB. Everything is saved in a `.tlcproj` file.

## Layout
```bash
run_smarttlc.py          Entry point
smarttlc/
    app.py               Main window, menus, docks, and workflow coordination
    canvas.py            Zoomable/pannable plate canvas and overlays
    config.py            Application constants and defaults
    project.py           .tlcproj dataclass model and JSON save/load
    imaging.py           Crop, perspective warp, channel split, illumination correction
    lanes.py             Reference lines, tilted lanes, median densitogram profiles
    spots.py             Peak detection, spot metrics, and bounds handling
    quant.py             Rf matching, linear calibration, and quantification
    export.py            Image, plot, CSV/Excel, and PDF report exports
    panels/              Workflow tabs (Image, Lanes, Spots, Results, Report)
tests/
    conftest.py          Shared fixtures
    test_core.py         Unit tests for core imaging, lanes, spots, and quantification
    test_app.py          GUI/workflow integration tests
test_data/
    uv254_two_lane_plate.tlcproj
    uv254_two_lane_plate_plate.png
    uv254_two_lane_plate_densitogram.png
    uv254_two_lane_plate_results.csv
    uv254_two_lane_plate_report.pdf
README.md
CHANGELOG.md             Version history
```
## License

MIT
