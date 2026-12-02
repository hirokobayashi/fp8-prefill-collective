#!/usr/bin/env python3
"""Analyze TTFT data from serving benchmarks and identify the knee point.

Usage:
  python analyze_ttft.py                   # scan current directory tree
  python analyze_ttft.py [dir1 dir2 ...]   # scan specific directories
  python analyze_ttft.py --gen-script      # also write fill_knee.sh with new rate points
"""

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

RPS_RE = re.compile(r"Request rate configured \(RPS\):\s+([\d.]+)")
MEAN_TTFT_RE = re.compile(r"Mean TTFT \(ms\):\s+([\d.]+)")
MED_TTFT_RE = re.compile(r"Median TTFT \(ms\):\s+([\d.]+)")
P99_TTFT_RE = re.compile(r"P99 TTFT \(ms\):\s+([\d.]+)")
FNAME_RE = re.compile(r"(tp\d+)-fp8-rr([\d.]+)\.log")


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
        "mean_ttft": float(mean.group(1)),
        "median_ttft": float(med.group(1)) if med else None,
        "p99_ttft": float(p99.group(1)) if p99 else None,
    }


def find_knee(points: list[dict]) -> dict | None:
    """
    Knee detection: find the first rate where mean TTFT exceeds 2x the
    minimum observed TTFT (baseline).  A secondary signal is the largest
    first-derivative jump in mean TTFT vs RPS.
    """
    if len(points) < 2:
        return None

    pts = sorted(points, key=lambda p: p["rps"])
    baseline = min(p["mean_ttft"] for p in pts)

    # 2x-baseline crossing
    threshold_knee = None
    for p in pts:
        if p["mean_ttft"] >= 2.0 * baseline:
            threshold_knee = p
            break

    # Largest derivative jump
    max_delta = 0.0
    deriv_knee = None
    for a, b in zip(pts, pts[1:]):
        d_rps = b["rps"] - a["rps"]
        if d_rps <= 0:
            continue
        slope = (b["mean_ttft"] - a["mean_ttft"]) / d_rps
        if slope > max_delta:
            max_delta = slope
            deriv_knee = b  # the point where the jump lands

    return {"threshold": threshold_knee, "derivative": deriv_knee}


def suggest_fill_rates(points: list[dict], knee_rps: float, n: int = 5) -> list[float]:
    """Return n evenly-spaced rates centered on knee_rps, avoiding existing ones."""
    existing = {p["rps"] for p in points}
    existing_sorted = sorted(existing)
    # find the gap just before knee_rps
    below = [r for r in existing_sorted if r < knee_rps]
    above = [r for r in existing_sorted if r >= knee_rps]
    lo = below[-1] if below else max(existing_sorted[0] - 1, 0.5)
    hi = above[0] if above else existing_sorted[-1] + 1.0
    step = (hi - lo) / (n + 1)
    candidates = [round(lo + step * k, 2) for k in range(1, n + 1)]
    return [r for r in candidates if r not in existing]


def collect_groups(dirs: list[Path]) -> dict[tuple, list[dict]]:
    """Return {(subdir_name, tp_label): [point, ...]}."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for d in dirs:
        for logfile in sorted(d.glob("*.log")):
            m = FNAME_RE.match(logfile.name)
            if not m:
                continue
            tp_label = m.group(1)
            rec = parse_log(logfile)
            if rec is None:
                continue
            rec["path"] = logfile
            groups[(d.name, tp_label)].append(rec)
    return groups


def print_table(label: str, points: list[dict], knee: dict | None) -> None:
    pts = sorted(points, key=lambda p: p["rps"])
    print(f"\n{'='*72}")
    print(f"  {label}")
    print(f"{'='*72}")
    print(f"  {'RPS':>6}  {'Mean TTFT':>10}  {'Median TTFT':>12}  {'P99 TTFT':>10}")
    print(f"  {'-'*6}  {'-'*10}  {'-'*12}  {'-'*10}")

    threshold_rps = knee["threshold"]["rps"] if knee and knee.get("threshold") else None
    deriv_rps = knee["derivative"]["rps"] if knee and knee.get("derivative") else None

    for p in pts:
        marker = ""
        if p["rps"] == threshold_rps:
            marker += " <-- 2x baseline"
        if p["rps"] == deriv_rps:
            marker += " <-- largest jump"
        med = f"{p['median_ttft']:>10.1f}" if p.get("median_ttft") is not None else f"{'N/A':>10}"
        p99 = f"{p['p99_ttft']:>10.1f}" if p.get("p99_ttft") is not None else f"{'N/A':>10}"
        print(f"  {p['rps']:>6.1f}  {p['mean_ttft']:>10.1f}  {med}  {p99}{marker}")

    if knee:
        if knee.get("threshold"):
            print(f"\n  Knee (2x baseline):    RPS={knee['threshold']['rps']}, Mean TTFT={knee['threshold']['mean_ttft']:.1f} ms")
        if knee.get("derivative"):
            print(f"  Knee (largest slope):  RPS={knee['derivative']['rps']}, Mean TTFT={knee['derivative']['mean_ttft']:.1f} ms")
    else:
        print("\n  (Insufficient data for knee detection)")


def generate_script(
    groups: dict[tuple, list[dict]],
    knees: dict[tuple, dict],
    out_path: Path,
    model: str,
    input_len: int,
) -> None:
    lines = [
        "#!/bin/bash",
        f"# Auto-generated fill script for knee-point densification",
        f"MODEL=\"{model}\"",
        "",
    ]
    for key, points in sorted(groups.items()):
        subdir, tp_label = key
        m_tp = re.search(r"\d+", tp_label)
        tp_num = int(m_tp.group()) if m_tp else 8
        knee = knees.get(key)
        if knee is None:
            continue
        # prefer threshold knee, fall back to derivative
        kp = knee.get("threshold") or knee.get("derivative")
        if kp is None:
            continue
        fill_rates = suggest_fill_rates(points, kp["rps"])
        if not fill_rates:
            continue
        lines.append(f"# {subdir} / {tp_label}  — knee at RPS={kp['rps']}")
        lines.append(f"mkdir -p {subdir}")
        rates_bash = " ".join(str(r) for r in fill_rates)
        lines += [
            f"for rr in {rates_bash}; do",
            f"    vllm bench serve \\",
            f"        --model $MODEL \\",
            f"        --backend vllm \\",
            f"        --dataset-name random \\",
            f"        --num-prompts 500 \\",
            f"        --random-input-len {input_len} \\",
            f"        --random-output-len 10 \\",
            f"        --tensor-parallel-size {tp_num} \\",
            f"        --request-rate $rr \\",
            f"        --seed 8190870 |& tee {subdir}/{tp_label}-fp8-rr${{rr}}.log",
            f"    sleep 5",
            f"done",
            "",
        ]
    out_path.write_text("\n".join(lines) + "\n")
    out_path.chmod(0o755)
    print(f"\nFill script written to: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dirs", nargs="*", help="Directories to scan (default: subdirs of current dir)")
    parser.add_argument("--gen-script", action="store_true", help="Write fill_knee.sh with suggested new rate points")
    parser.add_argument("--model", default="meta-llama/Llama-3.3-70B-Instruct")
    args = parser.parse_args()

    base = Path(".")
    if args.dirs:
        dirs = [Path(d) for d in args.dirs]
    else:
        # auto-discover: subdirs containing tp*-fp8-rr*.log files
        dirs = sorted(
            d for d in base.iterdir()
            if d.is_dir() and any(d.glob("tp*-fp8-rr*.log"))
        )
        # also check current dir itself
        if any(base.glob("tp*-fp8-rr*.log")):
            dirs = [base] + list(dirs)

    if not dirs:
        print("No serving log directories found.")
        sys.exit(1)

    groups = collect_groups(dirs)
    if not groups:
        print("No parseable logs found.")
        sys.exit(1)

    knees: dict[tuple, dict] = {}
    for key, points in sorted(groups.items()):
        subdir, tp_label = key
        label = f"{subdir} / {tp_label}"
        knee = find_knee(points)
        if knee is not None:
            knees[key] = knee
        print_table(label, points, knee)

    if args.gen_script:
        # infer input_len from directory name pattern input{N}
        input_len = 1024
        for d in dirs:
            m = re.search(r"input(\d+)", d.name)
            if m:
                input_len = int(m.group(1))
                break
        out_path = base / "fill_knee.sh"
        generate_script(groups, knees, out_path, args.model, input_len)


if __name__ == "__main__":
    main()
