#!/usr/bin/env python3
"""Parse serving benchmark logs and plot TTFT vs request rate per input length.

Usage:
  python3 plot_ttft.py               # scan subdirs, write ttft_input{N}.png
  python3 plot_ttft.py --show        # also open interactive window
  python3 plot_ttft.py --metric p99  # plot P99 instead of mean (default: mean)
  python3 plot_ttft.py --metric all  # plot both mean and P99
"""

import argparse
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

RPS_RE = re.compile(r"Request rate configured \(RPS\):\s+([\d.]+)")
MEAN_TTFT_RE = re.compile(r"Mean TTFT \(ms\):\s+([\d.]+)")
MED_TTFT_RE = re.compile(r"Median TTFT \(ms\):\s+([\d.]+)")
P99_TTFT_RE = re.compile(r"P99 TTFT \(ms\):\s+([\d.]+)")
FNAME_RE = re.compile(r"tp(\d+)-fp8-rr([\d.]+)\.log")

# Points above this are excluded from plots (out of graph range).
MAX_TTFT = 4000

# Explicitly excluded points — add tuples (input_len, config_label, rps) as needed.
EXCLUDE_POINTS: set[tuple] = set()


def parse_log(path: Path) -> dict | None:
    text = path.read_text()
    rps = RPS_RE.search(text)
    mean = MEAN_TTFT_RE.search(text)
    med = MED_TTFT_RE.search(text)
    p99 = P99_TTFT_RE.search(text)
    if not (rps and mean):
        return None
    return {
        "rps": float(rps.group(1)),
        "mean": float(mean.group(1)),
        "median": float(med.group(1)) if med else None,
        "p99": float(p99.group(1)) if p99 else None,
    }


def collect(base: Path) -> dict:
    """Return {input_len: {config_label: [{"rps":..,"mean":..,"p99":..}]}}"""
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
            tp = int(m.group(1))
            rec = parse_log(logfile)
            if rec is None:
                continue
            label = f"TP={tp}" + (" DP=2" if dp2 else "")
            if rec["mean"] > MAX_TTFT:
                continue
            if (input_len, label, rec["rps"]) in EXCLUDE_POINTS:
                continue
            data[input_len][label].append(rec)

    return data


def plot_input(input_len: int, series: dict, metric: str, out_path: Path, show: bool) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))

    # Consistent color/marker per config label
    style_cycle = [
        {"color": "#1f77b4", "marker": "o", "linestyle": "-"},
        {"color": "#ff7f0e", "marker": "s", "linestyle": "-"},
        {"color": "#2ca02c", "marker": "^", "linestyle": "-"},
        {"color": "#d62728", "marker": "D", "linestyle": "-"},
        {"color": "#9467bd", "marker": "v", "linestyle": "-"},
        {"color": "#8c564b", "marker": "P", "linestyle": "-"},
    ]

    for idx, (label, points) in enumerate(sorted(series.items())):
        pts = sorted(points, key=lambda p: p["rps"])
        rps = [p["rps"] for p in pts]
        style = style_cycle[idx % len(style_cycle)]

        if metric in ("mean", "all"):
            mean_vals = [p["mean"] for p in pts]
            ax.plot(rps, mean_vals, label=f"{label} mean",
                    **style, linewidth=2, markersize=6)

        if metric in ("p99", "all"):
            p99_vals = [p["p99"] for p in pts if p["p99"] is not None]
            rps_p99 = [p["rps"] for p in pts if p["p99"] is not None]
            if p99_vals:
                p99_style = dict(style, linestyle="--")
                ax.plot(rps_p99, p99_vals, label=f"{label} P99",
                        **p99_style, linewidth=1.5, markersize=5)

    ax.set_xlabel("Request Rate (req/s)", fontsize=12)
    ax.set_ylabel("TTFT (ms)", fontsize=12)
    ax.set_title(f"TTFT vs Request Rate  —  Input Length {input_len} tokens", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())
    plt.tight_layout()

    fig.savefig(out_path, dpi=150)
    print(f"Saved: {out_path}")
    if show:
        plt.show()
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--show", action="store_true", help="Open interactive plot window")
    parser.add_argument("--metric", choices=["mean", "p99", "all"], default="mean",
                        help="Which TTFT metric to plot (default: mean)")
    parser.add_argument("--outdir", default=".", help="Directory to write PNG files (default: .)")
    args = parser.parse_args()

    base = Path(".")
    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = collect(base)
    if not data:
        print("No log files found.")
        return

    for input_len in sorted(data.keys()):
        series = data[input_len]
        suffix = f"_{args.metric}" if args.metric != "mean" else ""
        out_path = out_dir / f"ttft_input{input_len}{suffix}.png"
        plot_input(input_len, series, args.metric, out_path, args.show)


if __name__ == "__main__":
    main()
