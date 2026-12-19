"""Phase 6: report data assembly, annotated plate rendering, and CSV/XLSX/PDF export."""
from __future__ import annotations

import csv
import html
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

import cv2
import numpy as np

from .config import APP_NAME, VERSION
from .lanes import applied_mass, lane_profile, lane_rgb_rows, line_y
from .quant import quantify_project
from .spots import estimate_noise, lane_point, smooth, spot_values

RESULTS_HEADERS = [
    "Lane",
    "Name",
    "Role",
    "Source",
    "Rf",
    "Centroid Rf",
    "Rf min",
    "Rf max",
    "Area",
    "% Area",
    "Norm %",
    "Height",
    "FWHM",
    "Tailing",
    "S/N",
    "Est. µg",
    "Est. mg/mL",
    "RGB",
    "ΔRGB",
    "Flag",
]

LANES_HEADERS = ["Name", "Role", "Amount", "Unit", "Volume (µL)", "Applied (µg)"]


def _fmt_num(value, digits: int = 4) -> str:
    if value is None:
        return ""
    return f"{float(value):.{digits}f}"


def _rgb_str(rgb, signed: bool = False) -> str:
    if rgb is None:
        return ""
    fmt = "{:+.0f}" if signed else "{:.0f}"
    return "/".join(fmt.format(float(c)) for c in rgb)


def build_report_data(
    color_img,
    project,
    project_file: Path | str | None = None,
    notes: str = "",
) -> dict:
    """Assemble metadata, lanes, calibration summary, audit log, and spot results."""
    lanes_out = []
    for lane in project.lanes:
        mass = applied_mass(lane)
        lanes_out.append({
            "id": lane["id"],
            "name": lane["name"],
            "role": lane.get("role", "test"),
            "amount": lane.get("amount"),
            "unit": lane.get("unit", ""),
            "volume": lane.get("volume"),
            "applied_ug": None if mass is None else round(float(mass), 4),
        })

    rad = int(getattr(project, "baseline_radius", 201))
    bmode = getattr(project, "baseline_mode", "rolling")
    cal_model = getattr(project, "cal_model", "linear")

    quant = (
        quantify_project(
            color_img,
            project,
            metric=project.quant_metric,
            rf_tol=float(project.rf_tolerance),
            exclude_origin=bool(project.exclude_origin),
            model=cal_model,
            baseline_radius=rad,
            baseline_mode=bmode,
        )
        if color_img is not None and project.origin and project.front and project.lanes and project.spots
        else {
            "metric": project.quant_metric,
            "model": cal_model,
            "anchor_rf": None,
            "fit": None,
            "control_points": [],
            "rows": [],
        }
    )

    extra_by_spot: dict[tuple, dict] = {}
    if color_img is not None and project.origin and project.front:
        for lane in project.lanes:
            mine = [s for s in project.spots if s.get("lane") == lane["id"]]
            if not mine:
                continue
            prof = lane_profile(
                color_img, lane, project.origin, project.front,
                project.densito_channel, project.polarity, True,
                baseline_radius=rad,
            )
            if prof is None:
                continue
            rf, signal = prof
            rgb_rows = lane_rgb_rows(color_img, lane, project.origin, project.front, rf)
            outside = (rf >= project.rf_window[0]) & (rf <= project.rf_window[1])
            for spot in mine:
                outside &= ~((rf >= spot["rf_min"]) & (rf <= spot["rf_max"]))
            background = (
                np.median(rgb_rows[outside], axis=0)
                if outside.sum() > 10
                else rgb_rows.mean(axis=0)
            )
            sm = smooth(signal)
            in_win = (rf >= project.rf_window[0]) & (rf <= project.rf_window[1])
            noise = estimate_noise(sm[in_win]) if in_win.sum() >= 10 else estimate_noise(sm)
            for spot in mine:
                vals = spot_values(
                    rf, signal, rgb_rows, spot, background,
                    baseline_mode=bmode, noise=noise,
                )
                if vals is not None:
                    key = (lane["id"], round(float(spot["rf_min"]), 4), round(float(spot["rf_max"]), 4))
                    extra_by_spot[key] = vals

    spots_out = []
    for r in quant["rows"]:
        key = (r.get("lane_id"), round(float(r["rf_min"]), 4), round(float(r["rf_max"]), 4))
        extra = extra_by_spot.get(key)
        flags = []
        if r.get("origin_flag"):
            flags.append("ORIGIN")
        if r.get("extrapolated"):
            flags.append("EXTRAPOLATED")
        if r.get("is_ref"):
            flags.append("REF")
        spots_out.append({
            "lane": r.get("lane", ""),
            "name": r.get("name", ""),
            "role": r.get("role", ""),
            "source": r.get("source", ""),
            "rf": r.get("rf"),
            "centroid": None if extra is None else round(float(extra["centroid"]), 4),
            "rf_min": r.get("rf_min"),
            "rf_max": r.get("rf_max"),
            "peak_area": r.get("peak_area"),
            "pct_area": r.get("pct_area"),
            "norm_pct": r.get("norm_pct"),
            "peak_height": r.get("peak_height"),
            "fwhm": r.get("fwhm"),
            "tailing": r.get("tailing"),
            "snr": r.get("snr"),
            "est_ug": r.get("est_ug"),
            "est_mg_ml": r.get("est_mg_ml"),
            "rgb": None if extra is None else [round(float(c), 1) for c in extra["rgb"]],
            "delta_rgb": None if extra is None else [round(float(c), 1) for c in extra["delta"]],
            "flag": ", ".join(flags),
        })

    fit = quant["fit"]
    calibration = None
    if fit is not None:
        calibration = {
            "metric": quant["metric"],
            "model": fit.model,
            "equation": fit.equation_text(),
            "anchor_rf": quant["anchor_rf"],
            "slope": fit.slope,
            "intercept": fit.intercept,
            "r2": fit.r2,
            "n_points": fit.n_points,
            "unit": fit.unit,
            "rsd_by_mass": fit.rsd_by_mass,
            "control_points": quant["control_points"],
        }

    img_size = f"{color_img.shape[1]} x {color_img.shape[0]} px" if color_img is not None else "—"
    metadata = {
        "app": f"{APP_NAME} {VERSION}",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "project_file": Path(project_file).name if project_file else "Unsaved project",
        "image_file": Path(project.image_path).name if project.image_path else "—",
        "image_size": img_size,
        "image_sha256": getattr(project, "image_sha256", "")[:16],
        "rotation_deg": int(project.rotation) * 90,
        "channel": project.channel,
        "illumination_corrected": bool(project.correct),
        "polarity": project.polarity,
        "bg_scale_pct": project.bg_scale,
        "densitogram_channel": project.densito_channel,
        "baseline_mode": bmode,
        "baseline_radius_rf": f"{rad / 1000.0:.2f}",
        "rf_window": f"{project.rf_window[0]:.2f} - {project.rf_window[1]:.2f}",
        "spot_sensitivity": f"{project.spot_sens} x noise",
        "quant_metric": project.quant_metric,
        "cal_model": cal_model,
        "rf_tolerance": f"{project.rf_tolerance:.3f}",
        "exclude_origin": bool(project.exclude_origin),
        "notes": notes.strip(),
    }

    return {
        "metadata": metadata,
        "lanes": lanes_out,
        "calibration": calibration,
        "spots": spots_out,
        "audit_log": list(getattr(project, "audit_log", [])),
    }


def render_annotated_plate(
    color_img: np.ndarray,
    project,
    spots_rows: list[dict] | None = None,
    show_lines: bool = True,
    show_lanes: bool = True,
    show_spots: bool = True,
    show_ruler: bool = True,
) -> np.ndarray:
    """Render a clean RGB copy of the plate with selectable overlays & Rf ruler."""
    img = np.ascontiguousarray(color_img.copy())
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    h, w = img.shape[:2]
    thick = max(2, int(round(min(h, w) / 400)))
    font_scale = max(0.5, min(h, w) / 1400.0)

    if show_lines and project.origin and project.front:
        for pts, colour in ((project.origin, (76, 201, 240)), (project.front, (247, 37, 133))):
            p1 = (int(round(pts[0][0])), int(round(pts[0][1])))
            p2 = (int(round(pts[1][0])), int(round(pts[1][1])))
            cv2.line(img, p1, p2, colour, thick, cv2.LINE_AA)

    if show_lanes:
        for lane in project.lanes:
            half = lane["width"] / 2.0
            bends = sorted(lane.get("bends") or [], key=lambda pt: pt[1])
            nodes = [lane["top"], *bends, lane["bottom"]]
            poly = np.array(
                [[x - half, y] for x, y in nodes] + [[x + half, y] for x, y in reversed(nodes)],
                dtype=np.int32,
            )
            cv2.polylines(img, [poly], True, (255, 209, 102), thick, cv2.LINE_AA)
            tx, ty = int(round(lane["top"][0])), max(18, int(round(lane["top"][1])) - 8)
            cv2.putText(img, str(lane["name"]), (tx - 30, ty),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 209, 102), thick, cv2.LINE_AA)

    if show_spots and spots_rows and project.origin and project.front:
        for r in spots_rows:
            x, y = lane_point(r["lane"], project.origin, project.front, r["values"]["rf"])
            cx, cy = int(round(x)), int(round(y))
            rad = max(8, int(round(r["lane"]["width"] * 0.14)))
            cv2.circle(img, (cx, cy), rad, (128, 237, 153), thick, cv2.LINE_AA)
            name = r["spot"].get("name", "")
            lbl = f"{name} {r['values']['rf']:.2f}" if name else f"{r['values']['rf']:.2f}"
            cv2.putText(img, lbl, (cx + rad + 4, cy + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.85, (128, 237, 153),
                        max(1, thick - 1), cv2.LINE_AA)

    if show_ruler and project.origin and project.front:
        margin = max(65, int(round(w * 0.10)))
        canvas = np.full((h, w + margin, 3), 21, dtype=np.uint8)
        canvas[:, margin:] = img
        y0 = line_y(project.origin, 0.0)
        y1 = line_y(project.front, 0.0)
        axis_x = margin - 14
        cv2.line(canvas, (axis_x, int(round(y0))), (axis_x, int(round(y1))),
                 (220, 220, 220), max(1, thick - 1), cv2.LINE_AA)
        for tick in np.linspace(0.0, 1.0, 11):
            ty = int(round(y0 + tick * (y1 - y0)))
            tlen = 10 if int(round(tick * 10)) % 2 == 0 else 6
            cv2.line(canvas, (axis_x - tlen, ty), (axis_x, ty),
                     (220, 220, 220), max(1, thick - 1), cv2.LINE_AA)
            if int(round(tick * 10)) % 2 == 0:
                cv2.putText(canvas, f"{tick:.1f}", (6, ty + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.8,
                            (230, 230, 230), max(1, thick - 1), cv2.LINE_AA)
        img = canvas

    return img


def _results_rows(report: dict) -> list[list]:
    rows = []
    for s in report["spots"]:
        rows.append([
            s["lane"],
            s.get("name", ""),
            s["role"],
            s["source"],
            s["rf"],
            s["centroid"],
            s["rf_min"],
            s["rf_max"],
            s["peak_area"],
            s.get("pct_area"),
            s.get("norm_pct"),
            s["peak_height"],
            s.get("fwhm"),
            s.get("tailing"),
            s.get("snr"),
            s["est_ug"],
            s["est_mg_ml"],
            _rgb_str(s["rgb"]),
            _rgb_str(s["delta_rgb"], signed=True),
            s["flag"],
        ])
    return rows


def _filter_columns(headers: list[str], rows: list[list], selected: list[str] | None):
    if not selected:
        return headers, rows
    keep = [i for i, h in enumerate(headers) if h in selected]
    if not keep:
        return headers, rows
    return [headers[i] for i in keep], [[r[i] for i in keep] for r in rows]


def _lanes_rows(report: dict) -> list[list]:
    return [
        [l["name"], l["role"], l["amount"], l["unit"], l["volume"], l["applied_ug"]]
        for l in report["lanes"]
    ]


def _summary_rows(report: dict) -> list[list]:
    rows = [[k.replace("_", " ").title(), v] for k, v in report["metadata"].items()]
    cal = report["calibration"]
    if cal is not None:
        rows.extend([
            ["", ""],
            ["Calibration Model", cal["model"]],
            ["Calibration Metric", cal["metric"]],
            ["Equation", cal["equation"]],
            ["Anchor Rf", round(cal["anchor_rf"], 4) if cal["anchor_rf"] is not None else ""],
            ["Slope", cal["slope"]],
            ["Intercept", cal["intercept"]],
            ["R²", cal["r2"]],
            ["Control Points (n)", cal["n_points"]],
        ])
        if cal.get("rsd_by_mass"):
            rsd_str = ", ".join(f"{m:g}µg: {r:.2f}%" for m, r in sorted(cal["rsd_by_mass"].items()))
            rows.append(["Replicate %RSD", rsd_str])
    else:
        rows.extend([["", ""], ["Calibration", "Not available (need ≥2 control lanes with mass and matched peaks)"]])
    audit = report.get("audit_log") or []
    if audit:
        rows.append(["", ""])
        rows.append(["Audit Log", f"{len(audit)} entries"])
        for entry in audit[-20:]:
            rows.append([entry.get("at", ""), entry.get("action", "")])
    return rows


def export_csv(path: str | Path, report: dict, columns: list[str] | None = None) -> Path:
    """Export the Results/Spots table as UTF-8-SIG CSV (Excel-friendly for µ)."""
    target = Path(path)
    headers, rows = _filter_columns(RESULTS_HEADERS, _results_rows(report), columns)
    with target.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(headers)
        for row in rows:
            writer.writerow(["" if v is None else v for v in row])
    return target


# ---------------------------------------------------------- minimal OOXML XLSX
def _col_letter(index: int) -> str:
    letters = ""
    n = index + 1
    while n > 0:
        n, rem = divmod(n - 1, 26)
        letters = chr(65 + rem) + letters
    return letters


def _sheet_xml(rows: list[list], header: bool = True) -> bytes:
    parts = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">',
        "<sheetData>",
    ]
    for r_idx, row in enumerate(rows, start=1):
        parts.append(f'<row r="{r_idx}">')
        style_attr = ' s="1"' if header and r_idx == 1 else ""
        for c_idx, val in enumerate(row):
            if val is None or val == "":
                continue
            ref = f"{_col_letter(c_idx)}{r_idx}"
            if isinstance(val, bool):
                text = "TRUE" if val else "FALSE"
                parts.append(
                    f'<c r="{ref}" t="inlineStr"{style_attr}><is><t>{text}</t></is></c>'
                )
            elif isinstance(val, (int, float, np.integer, np.floating)):
                num = float(val)
                if np.isfinite(num):
                    parts.append(f'<c r="{ref}"{style_attr}><v>{num:g}</v></c>')
            else:
                text = xml_escape(str(val))
                parts.append(
                    f'<c r="{ref}" t="inlineStr"{style_attr}><is><t xml:space="preserve">{text}</t></is></c>'
                )
        parts.append("</row>")
    parts.append("</sheetData></worksheet>")
    return "".join(parts).encode("utf-8")


def export_xlsx(path: str | Path, report: dict, columns: list[str] | None = None) -> Path:
    """Export a multi-sheet .xlsx workbook (Results, Lanes, Summary) with stdlib only."""
    target = Path(path)
    headers, res_rows = _filter_columns(RESULTS_HEADERS, _results_rows(report), columns)
    sheets = [
        ("Results", [headers] + res_rows),
        ("Lanes", [LANES_HEADERS] + _lanes_rows(report)),
        ("Summary", [["Field", "Value"]] + _summary_rows(report)),
    ]

    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        + "".join(
            f'<Override PartName="/xl/worksheets/sheet{i}.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            for i in range(1, len(sheets) + 1)
        )
        + "</Types>"
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="xl/workbook.xml"/>'
        "</Relationships>"
    )
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        "<sheets>"
        + "".join(
            f'<sheet name="{xml_escape(name)}" sheetId="{i}" r:id="rId{i}"/>'
            for i, (name, _) in enumerate(sheets, start=1)
        )
        + "</sheets></workbook>"
    )
    workbook_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        + "".join(
            f'<Relationship Id="rId{i}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            f'Target="worksheets/sheet{i}.xml"/>'
            for i in range(1, len(sheets) + 1)
        )
        + f'<Relationship Id="rId{len(sheets) + 1}" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" '
        'Target="styles.xml"/>'
        "</Relationships>"
    )
    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<fonts count="2">'
        '<font><sz val="11"/><name val="Calibri"/></font>'
        '<font><b/><sz val="11"/><name val="Calibri"/></font>'
        "</fonts>"
        '<fills count="2">'
        '<fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill>'
        "</fills>"
        '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="2">'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
        '<xf numFmtId="0" fontId="1" fillId="0" borderId="0" xfId="0" applyFont="1"/>'
        "</cellXfs>"
        "</styleSheet>"
    )

    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types.encode("utf-8"))
        zf.writestr("_rels/.rels", root_rels.encode("utf-8"))
        zf.writestr("xl/workbook.xml", workbook_xml.encode("utf-8"))
        zf.writestr("xl/_rels/workbook.xml.rels", workbook_rels.encode("utf-8"))
        zf.writestr("xl/styles.xml", styles_xml.encode("utf-8"))
        for i, (_, rows) in enumerate(sheets, start=1):
            zf.writestr(f"xl/worksheets/sheet{i}.xml", _sheet_xml(rows))
    return target


def validate_xlsx(path: str | Path) -> list[str]:
    """Quick helper verifying XML integrity and returning sheet names."""
    with zipfile.ZipFile(path, "r") as zf:
        for name in zf.namelist():
            if name.endswith(".xml") or name.endswith(".rels"):
                ET.fromstring(zf.read(name))
        wb = ET.fromstring(zf.read("xl/workbook.xml"))
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    return [el.attrib["name"] for el in wb.findall(".//m:sheet", ns)]


# ------------------------------------------------------------------ HTML / PDF
def _html_table(headers: list[str], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return (
        '<table width="100%" cellspacing="0" cellpadding="3" '
        'style="border-collapse:collapse; font-size:7.5pt;">'
        f"<thead><tr style='background:#e9ecef;'>{head}</tr></thead>"
        f"<tbody>{body}</tbody></table>"
    )


def render_report_html(
    report: dict,
    plate_res: str | None = None,
    densito_res: str | None = None,
    cal_res: str | None = None,
    columns: list[str] | None = None,
) -> str:
    """Build printable HTML for QTextDocument PDF export."""
    meta = report["metadata"]
    cal = report["calibration"]
    esc = html.escape

    meta_pairs = [
        ("Project", meta["project_file"]),
        ("Image", f"{meta['image_file']} ({meta['image_size']})"),
        ("Image SHA-256", meta.get("image_sha256") or "—"),
        ("Generated", meta["generated_at"]),
        ("Channel / Polarity", f"{meta['channel']} / {meta['polarity']}"),
        ("Illumination correction", f"{'Yes' if meta['illumination_corrected'] else 'No'} (scale {meta['bg_scale_pct']}%)"),
        ("Baseline / Densitogram", f"{meta['baseline_mode']} ({meta['baseline_radius_rf']} Rf) / {meta['densitogram_channel']}"),
        ("Rf window / Sensitivity", f"{meta['rf_window']} / {meta['spot_sensitivity']}"),
        ("Quantification", f"{meta['quant_metric']} | {meta['cal_model']} | tol {meta['rf_tolerance']} | exclude origin: {'Yes' if meta['exclude_origin'] else 'No'}"),
    ]
    meta_rows = "".join(
        f"<tr><td style='color:#495057; font-weight:bold; width:28%;'>{esc(k)}</td><td>{esc(str(v))}</td></tr>"
        for k, v in meta_pairs
    )
    notes_html = (
        f"<p><b>Notes:</b> {esc(meta['notes'])}</p>" if meta.get("notes") else ""
    )

    if cal is not None:
        rsd_html = ""
        if cal.get("rsd_by_mass"):
            parts = [f"{m:g}µg: {r:.1f}%" for m, r in sorted(cal["rsd_by_mass"].items())]
            rsd_html = f" &nbsp;|&nbsp; %RSD: {esc(', '.join(parts))}"
        cal_text = (
            f"Model: <b>{esc(cal['model'])}</b> ({esc(cal['metric'])}) &nbsp;|&nbsp; "
            f"Fit: <b>{esc(cal['equation'])}</b> &nbsp;|&nbsp; "
            f"R² = <b>{cal['r2']:.4f}</b> &nbsp;|&nbsp; "
            f"n = {cal['n_points']} &nbsp;|&nbsp; "
            f"Anchor Rf = {cal['anchor_rf']:.3f}{rsd_html}"
        )
    else:
        cal_text = "No calibration curve fitted (need ≥2 control lanes with applied mass and matched peaks)."

    images_block = ""
    if plate_res:
        images_block += (
            "<h3>Plate Image</h3>"
            f'<p align="center"><img src="{plate_res}"/></p>'
        )
    if densito_res:
        images_block += (
            "<h3>Densitogram</h3>"
            f'<p align="center"><img src="{densito_res}"/></p>'
        )
    if cal_res:
        images_block += (
            "<h3>Calibration Curve</h3>"
            f'<p align="center"><img src="{cal_res}"/></p>'
        )

    lanes_table = _html_table(
        LANES_HEADERS,
        [
            [
                str(l["name"]),
                str(l["role"]),
                "" if l["amount"] is None else f"{l['amount']:g}",
                str(l["unit"]),
                "" if l["volume"] is None else f"{l['volume']:g}",
                "" if l["applied_ug"] is None else f"{l['applied_ug']:.4f}",
            ]
            for l in report["lanes"]
        ],
    )

    default_pdf_cols = [
        "Lane", "Name", "Role", "Rf", "Area", "% Area", "Norm %",
        "Height", "Est. µg", "Est. mg/mL", "Flag",
    ]
    chosen = columns if columns else default_pdf_cols
    headers, raw_rows = _filter_columns(RESULTS_HEADERS, _results_rows(report), chosen)
    str_rows = [
        ["" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v)) for v in row]
        for row in raw_rows
    ]
    results_table = _html_table(headers, str_rows)

    return f"""
    <html>
    <head>
      <style>
        body {{ font-family: sans-serif; color: #212529; font-size: 9pt; }}
        h1 {{ font-size: 16pt; margin-bottom: 2px; color: #151326; }}
        h2 {{ font-size: 12pt; margin-top: 14px; border-bottom: 1px solid #ced4da; padding-bottom: 2px; }}
        h3 {{ font-size: 10pt; margin-top: 10px; margin-bottom: 4px; }}
        th, td {{ border: 1px solid #ced4da; text-align: left; }}
      </style>
    </head>
    <body>
      <h1>{esc(meta['app'])} — Analysis Report</h1>
      <table width="100%" cellspacing="0" cellpadding="3" style="border-collapse:collapse; margin-top:6px;">
        {meta_rows}
      </table>
      {notes_html}

      <h2>Lanes</h2>
      {lanes_table}

      <h2>Calibration</h2>
      <p>{cal_text}</p>

      <h2>Spot Results</h2>
      {results_table}

      {images_block}
    </body>
    </html>
    """


def _fit_qimage(img, max_w: int, max_h: int):
    from PySide6 import QtCore
    if img.width() <= max_w and img.height() <= max_h:
        return img
    return img.scaled(max_w, max_h, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)


def numpy_rgb_to_qimage(rgb: np.ndarray):
    from PySide6 import QtGui
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, ch = arr.shape
    return QtGui.QImage(arr.data, w, h, ch * w, QtGui.QImage.Format_RGB888).copy()


def export_plot_qimage(plot_widget, width: int = 1200):
    """Export a high-DPI QImage from a pyqtgraph PlotWidget (falls back to grab())."""
    try:
        import pyqtgraph.exporters as exporters
        exp = exporters.ImageExporter(plot_widget.plotItem)
        exp.parameters()["width"] = int(width)
        return exp.export(toBytes=True)
    except Exception:
        return plot_widget.grab().toImage()


def export_pdf(
    path: str | Path,
    report: dict,
    plate_image=None,
    densito_image=None,
    cal_image=None,
    columns: list[str] | None = None,
) -> Path:
    """Export an A4 PDF report using PySide6 QPdfWriter + QTextDocument."""
    from PySide6 import QtCore, QtGui

    target = Path(path)
    writer = QtGui.QPdfWriter(str(target))
    writer.setPageSize(QtGui.QPageSize(QtGui.QPageSize.A4))
    writer.setResolution(150)
    writer.setPageMargins(QtCore.QMarginsF(12, 12, 12, 12), QtGui.QPageLayout.Millimeter)

    doc = QtGui.QTextDocument()
    plate_res = densito_res = cal_res = None
    for name, img, bounds in (
        ("plate.png", plate_image, (620, 760)),
        ("densito.png", densito_image, (960, 400)),
        ("cal.png", cal_image, (740, 420)),
    ):
        if img is not None and not img.isNull():
            fitted = _fit_qimage(img, *bounds)
            url = QtCore.QUrl(name)
            doc.addResource(QtGui.QTextDocument.ImageResource, url, fitted)
            if name == "plate.png":
                plate_res = name
            elif name == "densito.png":
                densito_res = name
            else:
                cal_res = name

    doc.setHtml(render_report_html(report, plate_res, densito_res, cal_res, columns=columns))
    doc.print_(writer)
    return target
