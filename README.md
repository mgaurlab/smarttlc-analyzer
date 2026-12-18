# SmartTLC Analyzer

Open-source TLC plate image analysis in Python. Early development: Linux only for now.

## Install (Ubuntu / Debian)

    sudo apt install python3-venv libxcb-cursor0
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    python smarttlc.py

`python smarttlc.py --check` prints the installed versions.

## Works now

Open or drag in an image, zoom and pan, rotate, crop and straighten by four corners, pick a channel, correct illumination, adjust a view-only display (neutral, invert, contrast), read pixel values, save and reopen projects.
Origin and solvent-front lines, lanes and live densitograms. Spot detection with editable bounds, Rf, area and RGB. Results and Report tabs are placeholders.

## Roadmap

- [x] Phase 1: application framework
- [x] Phase 2: crop, perspective and illumination correction
- [x] Phase 3: origin, solvent front and lanes
- [x] Phase 4: spot detection, highlighting and editing
- [ ] Phase 5: Rf, calibration and quantification
- [ ] Phase 6: CSV, Excel and PDF reports
- [ ] Phase 7: packaging and validation

## License

MIT
