#!/usr/bin/env python3
"""Export serving benchmark TTFT data to Excel with charts and error bars.

Averaged points (3-run remeasures) show ± error bars in charts derived from
the individual run logs in each input*/remeasure/ directory.

Usage:
  python3 export_excel.py                    # writes ttft_results.xlsx
  python3 export_excel.py --out results.xlsx
"""

import argparse
import re
from collections import defaultdict
from pathlib import Path

from openpyxl import Workbook
from openpyxl.chart import ScatterChart
from openpyxl.chart.data_source import AxDataSource, NumDataSource, NumRef
from openpyxl.chart.error_bar import ErrorBars
from openpyxl.chart.series import Series, SeriesLabel
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

RPS_RE      = re.compile(r"Request rate configured \(RPS\):\s+([\d.]+)")
MEAN_RE     = re.compile(r"Mean TTFT \(ms\):\s+([\d.]+)")
MED_RE      = re.compile(r"Median TTFT \(ms\):\s+([\d.]+)")
P99_RE      = re.compile(r"P99 TTFT \(ms\):\s+([\d.]+)")
FNAME_RE    = re.compile(r"tp(\d+)-fp8-rr([\d.]+)\.log")
AVERAGED_RE = re.compile(r"# Averaged from \d+ remeasure runs: (.+)")

MAX_TTFT = 4000
EXCLUDE_POINTS: set[tuple] = set()
EXCLUDE_CONFIGS = {"TP=2", "TP=4"}  # standalone TP=4 and TP=2 not used in paper

HEADER_FILL = PatternFill("solid", fgColor="1F4E79")
HEADER_FONT = Font(color="FFFFFF", bold=True)
ALT_FILL    = PatternFill("solid", fgColor="D6E4F0")
ERR_FILL    = PatternFill("solid", fgColor="FFF2CC")
AVG_FILL    = PatternFill("solid", fgColor="E2EFDA")

# Columns per config (0-indexed offsets from config start column):
#  0: RPS | 1: Mean | 2: Mean err+ | 3: Mean err- |
#  4: Median | 5: P99 | 6: P99 err+ | 7: P99 err- | 8: Notes
NCOLS = 9
COL_HEADERS = [
    "RPS (req/s)", "Mean TTFT (ms)", "Mean err+ (ms)", "Mean err- (ms)",
    "Median TTFT (ms)", "P99 TTFT (ms)", "P99 err+ (ms)", "P99 err- (ms)", "Notes",
]


def parse_log(path: Path) -> dict | None:
    text = path.read_text()
    mean = MEAN_RE.search(text)
    if not mean:
        return None
    rps  = RPS_RE.search(text)
    med  = MED_RE.search(text)
    p99  = P99_RE.search(text)
    avg  = AVERAGED_RE.search(text)
    return {
        "rps":            float(rps.group(1)) if rps else None,
        "mean":           float(mean.group(1)),
        "median":         float(med.group(1)) if med else None,
        "p99":            float(p99.group(1)) if p99 else None,
        "mean_err_plus":  0.0,
        "mean_err_minus": 0.0,
        "p99_err_plus":   0.0,
        "p99_err_minus":  0.0,
        "notes":          "",
        "_run_files":     [f.strip() for f in avg.group(1).split(",")] if avg else None,
    }


def _fill_error_fields(rec: dict, parent_dir: Path) -> None:
    """Load per-run logs and compute ± deviations for an averaged point."""
    run_files = rec.pop("_run_files", None)
    if not run_files:
        return
    remeasure_dir = parent_dir / "remeasure"
    runs = []
    for fname in run_files:
        p = remeasure_dir / fname
        if p.exists():
            r = parse_log(p)
            if r:
                runs.append(r)
    if not runs:
        return
    means = [r["mean"] for r in runs]
    p99s  = [r["p99"]  for r in runs if r["p99"] is not None]
    n     = len(runs)
    rec["mean_err_plus"]  = max(means) - rec["mean"]
    rec["mean_err_minus"] = rec["mean"] - min(means)
    if p99s:
        rec["p99_err_plus"]  = max(p99s) - rec["p99"]
        rec["p99_err_minus"] = rec["p99"] - min(p99s)
    rec["notes"] = f"avg n={n}"


def collect(base: Path) -> dict[int, dict[str, list]]:
    data: dict[int, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for d in sorted(base.iterdir()):
        if not d.is_dir():
            continue
        m_in = re.search(r"input(\d+)", d.name)
        if not m_in:
            continue
        input_len = int(m_in.group(1))
        dp2 = "-dp2" in d.name
        for logfile in sorted(d.glob("tp*-fp8-rr*.log")):
            m = FNAME_RE.match(logfile.name)
            if not m:
                continue
            tp  = int(m.group(1))
            rec = parse_log(logfile)
            if rec is None:
                continue
            if rec["rps"] is None:
                rec["rps"] = float(m.group(2))
            label = f"TP={tp}" + (" DP=2" if dp2 else "")
            if label in EXCLUDE_CONFIGS:
                rec.pop("_run_files", None)
                continue
            if rec["mean"] > MAX_TTFT:
                rec.pop("_run_files", None)
                continue
            if (input_len, label, rec["rps"]) in EXCLUDE_POINTS:
                rec.pop("_run_files", None)
                continue
            if rec["_run_files"]:
                _fill_error_fields(rec, d)
            else:
                rec.pop("_run_files", None)
            data[input_len][label].append(rec)
    for input_len in data:
        for label in data[input_len]:
            data[input_len][label].sort(key=lambda p: p["rps"])
    return data


def _cell_range_str(sheet_title: str, col: int, row_start: int, row_end: int) -> str:
    c = get_column_letter(col)
    # Escape single quotes in sheet name
    safe = sheet_title.replace("'", "''")
    return f"'{safe}'!${c}${row_start}:${c}${row_end}"


def write_data_sheet(wb: Workbook, input_len: int, series: dict[str, list]) -> None:
    ws = wb.create_sheet(title=f"Input {input_len}")
    configs = sorted(series.keys())

    col = 1
    config_col_starts: dict[str, int] = {}

    for cfg in configs:
        config_col_starts[cfg] = col

        # Config header
        ws.merge_cells(start_row=1, start_column=col, end_row=1, end_column=col + NCOLS - 1)
        hdr = ws.cell(row=1, column=col, value=cfg)
        hdr.font = HEADER_FONT
        hdr.fill = HEADER_FILL
        hdr.alignment = Alignment(horizontal="center")

        # Sub-headers
        for off, label in enumerate(COL_HEADERS):
            c = ws.cell(row=2, column=col + off, value=label)
            c.font = Font(bold=True)
            c.alignment = Alignment(horizontal="center")
            if off in (2, 3, 6, 7):
                c.fill = ERR_FILL

        # Data rows
        for row_i, pt in enumerate(series[cfg], start=3):
            row_fill = ALT_FILL if row_i % 2 == 1 else None
            vals = [
                pt["rps"], pt["mean"],
                pt["mean_err_plus"], pt["mean_err_minus"],
                pt["median"],
                pt["p99"], pt["p99_err_plus"], pt["p99_err_minus"],
                pt["notes"],
            ]
            is_avg = bool(pt["notes"])
            for off, val in enumerate(vals):
                c = ws.cell(row=row_i, column=col + off, value=val)
                if isinstance(val, float):
                    c.number_format = "0.00"
                if is_avg:
                    c.fill = AVG_FILL
                elif row_fill:
                    c.fill = row_fill

        # Column widths
        ws.column_dimensions[get_column_letter(col)].width = 12
        for off in range(1, NCOLS - 1):
            ws.column_dimensions[get_column_letter(col + off)].width = 16
        ws.column_dimensions[get_column_letter(col + NCOLS - 1)].width = 10  # Notes

        col += NCOLS + 1  # +1 blank separator

    # Charts
    max_rows = max(len(pts) for pts in series.values())
    chart_row = max_rows + 4

    metrics = [
        ("Mean TTFT", 1, 2, 3),   # (label, val_off, err+_off, err-_off)
        ("P99 TTFT",  5, 6, 7),
    ]

    for idx, (metric_label, val_off, errp_off, errm_off) in enumerate(metrics):
        chart = ScatterChart()
        chart.scatterStyle = "lineMarker"
        chart.title = f"{metric_label} vs Request Rate  (Input {input_len} tokens)"
        chart.style = 10
        chart.y_axis.title = f"{metric_label} (ms)"
        chart.x_axis.title = "Request Rate (req/s)"
        chart.width = 22
        chart.height = 14

        for cfg in configs:
            sc      = config_col_starts[cfg]
            nrow    = len(series[cfg])
            row_end = 2 + nrow

            x_f = _cell_range_str(ws.title, sc,           3, row_end)
            y_f = _cell_range_str(ws.title, sc + val_off, 3, row_end)

            s = Series(
                xVal=AxDataSource(numRef=NumRef(f=x_f)),
                yVal=NumDataSource(numRef=NumRef(f=y_f)),
            )
            s.title         = SeriesLabel(v=cfg)
            s.smooth        = False
            s.marker.symbol = "circle"
            s.marker.size   = 4

            if any(pt["notes"] for pt in series[cfg]):
                plus_f  = _cell_range_str(ws.title, sc + errp_off, 3, row_end)
                minus_f = _cell_range_str(ws.title, sc + errm_off, 3, row_end)
                s.errBars = ErrorBars(
                    errDir="y",
                    errBarType="both",
                    errValType="cust",
                    plus=NumDataSource(numRef=NumRef(f=plus_f)),
                    minus=NumDataSource(numRef=NumRef(f=minus_f)),
                )

            chart.series.append(s)

        if idx == 0:
            ws.add_chart(chart, f"A{chart_row}")
        else:
            right_col = get_column_letter(len(configs) * (NCOLS + 1) + 2)
            ws.add_chart(chart, f"{right_col}{chart_row}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="ttft_results.xlsx",
                        help="Output file (default: ttft_results.xlsx)")
    args = parser.parse_args()

    data = collect(Path("."))
    if not data:
        print("No log files found.")
        return

    wb = Workbook()
    if wb.active:
        wb.remove(wb.active)

    for input_len in sorted(data.keys()):
        write_data_sheet(wb, input_len, data[input_len])

    out_path = Path(args.out)
    wb.save(out_path)
    print(f"Saved: {out_path}  ({len(data)} sheets: {', '.join(f'Input {n}' for n in sorted(data))})")


if __name__ == "__main__":
    main()
