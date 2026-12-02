#!/usr/bin/env python3
"""Compute 3-run averages from remeasure/ subdirectories and write synthetic log
files into the parent input* directory.

Each remeasure group (tp8-fp8-rr7.6-r1.log, -r2, -r3) produces one averaged file
(tp8-fp8-rr7.6.log) in the main directory, overwriting any existing single-run file
at that RPS.  The r1/r2/r3 originals are preserved in remeasure/.

Usage:
  python3 compute_averages.py          # dry-run: print what would be written
  python3 compute_averages.py --apply  # write the averaged files
"""

import argparse
import re
from collections import defaultdict
from pathlib import Path

RPS_RE      = re.compile(r"Request rate configured \(RPS\):\s+([\d.]+)")
MEAN_RE     = re.compile(r"Mean TTFT \(ms\):\s+([\d.]+)")
MEDIAN_RE   = re.compile(r"Median TTFT \(ms\):\s+([\d.]+)")
P99_RE      = re.compile(r"P99 TTFT \(ms\):\s+([\d.]+)")
REMEASURE_RE = re.compile(r"((?:tp|dp)\d*-?fp8-rr[\d.]+)-r(\d+)\.log")
# More general: match any *-fp8-rr*-rN.log
REMEASURE_RE = re.compile(r"(.+-fp8-rr[\d.]+)-r(\d+)\.log")


def parse_log(path: Path) -> dict | None:
    text = path.read_text()
    rps  = RPS_RE.search(text)
    mean = MEAN_RE.search(text)
    med  = MEDIAN_RE.search(text)
    p99  = P99_RE.search(text)
    if not (rps and mean):
        return None
    return {
        "rps":    float(rps.group(1)),
        "mean":   float(mean.group(1)),
        "median": float(med.group(1)) if med else None,
        "p99":    float(p99.group(1)) if p99 else None,
    }


def avg(vals: list[float]) -> float:
    return sum(vals) / len(vals)


def make_synthetic_log(rps: float, mean: float, median: float | None,
                        p99: float | None, n_runs: int, sources: list[str]) -> str:
    lines = [
        f"# Averaged from {n_runs} remeasure runs: {', '.join(sources)}",
        f"Request rate configured (RPS):                    {rps}",
        f"Mean TTFT (ms):                          {mean:.2f}",
    ]
    if median is not None:
        lines.append(f"Median TTFT (ms):                        {median:.2f}")
    if p99 is not None:
        lines.append(f"P99 TTFT (ms):                           {p99:.2f}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--apply", action="store_true",
                        help="Write averaged files (default: dry-run only)")
    args = parser.parse_args()

    base = Path(".")
    any_written = False

    for input_dir in sorted(base.glob("input*")):
        if not input_dir.is_dir():
            continue
        remeasure_dir = input_dir / "remeasure"
        if not remeasure_dir.is_dir():
            continue

        # Group r1/r2/r3 files by base name (e.g. "tp8-fp8-rr7.6")
        groups: dict[str, list[Path]] = defaultdict(list)
        for f in sorted(remeasure_dir.glob("*.log")):
            m = REMEASURE_RE.match(f.name)
            if m:
                groups[m.group(1)].append(f)

        for basename, files in sorted(groups.items()):
            files = sorted(files)
            runs = [parse_log(f) for f in files]
            valid = [r for r in runs if r is not None]
            if len(valid) < 2:
                print(f"  SKIP  {input_dir.name}/{basename}: only {len(valid)} valid run(s)")
                continue

            rps      = valid[0]["rps"]
            mean_avg = avg([r["mean"] for r in valid])
            med_vals = [r["median"] for r in valid if r["median"] is not None]
            p99_vals = [r["p99"]    for r in valid if r["p99"]    is not None]
            med_avg  = avg(med_vals) if med_vals else None
            p99_avg  = avg(p99_vals) if p99_vals else None

            out_path = input_dir / f"{basename}.log"
            tag = " [OOR>4000]" if mean_avg > 4000 else ""
            existing = out_path.exists()
            action = "overwrite" if existing else "create"
            print(
                f"  {action:9s}  {input_dir.name}/{basename}.log"
                f"  rps={rps}  mean={mean_avg:.1f}ms  n={len(valid)}{tag}"
            )

            if args.apply:
                out_path.write_text(
                    make_synthetic_log(rps, mean_avg, med_avg, p99_avg,
                                       len(valid), [f.name for f in files])
                )
                any_written = True

    if not args.apply:
        print("\nDry-run only. Run with --apply to write files.")
    elif any_written:
        print("\nDone. Averaged files written.")
    else:
        print("\nNo remeasure directories found.")


if __name__ == "__main__":
    main()
