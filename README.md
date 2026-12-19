# SmartTLC Analyzer

Open-source TLC plate image analysis in Python. Early development: Linux first.

## Install (Ubuntu / Debian)

    sudo apt install python3-venv libxcb-cursor0
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    python run_smarttlc.py

`python run_smarttlc.py --check` prints the installed versions. Try the demo with
`python run_smarttlc.py test_data/uv254_plate.tlcproj`.

## What it does

Open or drag in a plate photo; crop and straighten it by four corners; choose a channel and correct uneven
illumination; adjust a view-only display (neutral background, invert, contrast); place tilted origin and
solvent-front lines and lanes; see live densitograms; detect spots, edit their bounds, and read Rf, height,
area and RGB. Everything is saved in a `.tlcproj` file.

## Layout

    run_smarttlc.py        starts the program
    smarttlc/              project.py, imaging.py (Phase 2), lanes.py (3), spots.py (4), canvas.py, app.py
    smarttlc/panels/       one tab per phase
    tests/                 pip install -r requirements-dev.txt, then: pytest
    test_data/             a test plate with a ready analysis and expected results

## Roadmap

- [x] Phase 1: application framework
- [x] Phase 2: crop, perspective and illumination correction
- [x] Phase 3: origin, solvent front and lanes
- [x] Phase 4: spot detection, bounds, area and RGB
- [x] Phase 4b: background themes and export of images, graphs and tables
- [x] Phase 5: Rf matching, calibration and quantification
- [x] Phase 6: CSV, Excel and PDF reports
- [x] Phase 7: packaging and validation

## License

MIT
