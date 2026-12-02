#!/usr/bin/env python3
"""Generate bench_serve scripts to measure points around the TTFT knee.

For each (input_dir, tp) config, finds the adjacent pair of existing rate
points where TTFT jumps the most, then generates a script that measures
N evenly-spaced rates between those two points.

Usage:
  python3 gen_knee_bench.py            # scan subdirs, write per-dir scripts
  python3 gen_knee_bench.py --n 5      # 5 fill points per gap (default: 4)
  python3 gen_knee_bench.py --dry-run  # print scripts without writing
"""

import argparse
import re
from collections import defaultdict
from pathlib import Path

MODEL = "meta-llama/Llama-3.3-70B-Instruct"
DURATION_S = 120  # target seconds per rate point
OUTPUT_LEN = 10
SEED = 8190870

RPS_RE = re.compile(r"Request rate configured \(RPS\):\s+([\d.]+)")
MEAN_TTFT_RE = re.compile(r"Mean TTFT \(ms\):\s+([\d.]+)")
FNAME_RE = re.compile(r"tp(\d+)-fp8-rr([\d.]+)\.log")


def parse_log(path: Path) -> dict | None:
    text = path.read_text()
    rps = RPS_RE.search(text)
    mean = MEAN_TTFT_RE.search(text)
    if not (rps and mean):
        return None
    return {"rps": float(rps.group(1)), "mean_ttft": float(mean.group(1))}


def find_biggest_jump_gap(points: list[dict]) -> tuple[float, float] | None:
    """Return (lo_rps, hi_rps) of the adjacent pair with the largest relative TTFT jump.

    Using ratio (b/a) rather than absolute difference avoids picking a gap
    that's already deep in saturation territory.
    """
    pts = sorted(points, key=lambda p: p["rps"])
    if len(pts) < 2:
        return None
    max_ratio = 0.0
    gap = (pts[0]["rps"], pts[1]["rps"])
    for a, b in zip(pts, pts[1:]):
        ratio = b["mean_ttft"] / a["mean_ttft"] if a["mean_ttft"] > 0 else 0.0
        if ratio > max_ratio:
            max_ratio = ratio
            gap = (a["rps"], b["rps"])
    return gap


def fill_rates(lo: float, hi: float, n: int, existing: set[float]) -> list[float]:
    """N evenly-spaced rates strictly between lo and hi, excluding existing ones."""
    step = (hi - lo) / (n + 1)
    candidates = [round(lo + step * k, 2) for k in range(1, n + 1)]
    return [r for r in candidates if r not in existing]


def make_script(tp: int, input_len: int, rates: list[float], out_dir: Path, dp2: bool) -> str:
    rate_str = " ".join(str(r) for r in rates)
    log_prefix = out_dir.name + "/" if out_dir.name != "." else ""
    server_block = [
        "# --- Start server ---",
        f"vllm serve $MODEL \\",
        f"    --port 8000 \\",
        f"    --gpu-memory-utilization 0.9 \\",
        f"    --trust-remote-code \\",
        f"    --tensor-parallel-size {tp} \\",
        f"    --quantization fp8 \\",
        f"    --disable-log-requests \\",
        f"    --disable-uvicorn-access-log \\",
    ]
    if not dp2:
        server_block.append("    --no-enable-prefix-caching &")
    else:
        server_block += [
            "    --no-enable-prefix-caching \\",
            "    --data-parallel-size 2 &",
        ]
    server_block.append("SERVER_PID=$!")
    server_block.append("")

    lines = [
        "#!/bin/bash",
        f"# Knee-fill benchmark: input={input_len}, tp={tp}" + (" dp=2" if dp2 else ""),
        f"# Rates: {rate_str}",
        f"MODEL=\"{MODEL}\"",
        "",
    ] + server_block + [
        "# --- Wait for server to be ready ---",
        "echo 'Waiting for server...'",
        "until curl -sf http://localhost:8000/health > /dev/null 2>&1; do",
        "    sleep 5",
        "done",
        "echo 'Server ready.'",
        "",
        "# --- Run benchmarks ---",
        f"# num_prompts = RPS x {DURATION_S}s, so each run lasts ~{DURATION_S}s",
        f"for rr in {rate_str}; do",
        f"    num_prompts=$(awk \"BEGIN {{printf \\\"%d\\\", int($rr * {DURATION_S} + 0.5)}}\")",
        f"    vllm bench serve \\",
        f"        --model $MODEL \\",
        f"        --backend vllm \\",
        f"        --dataset-name random \\",
        f"        --num-prompts $num_prompts \\",
        f"        --random-input-len {input_len} \\",
        f"        --random-output-len {OUTPUT_LEN} \\",
        f"        --request-rate $rr \\",
        f"        --seed {SEED} |& tee {log_prefix}tp{tp}-fp8-rr${{rr}}.log",
        f"    echo 'Cooling down server before next rate...'",
        f"    sleep 60",
        f"done",
        "",
        "# --- Stop server and wait for GPU memory to free ---",
        "kill $SERVER_PID",
        "wait $SERVER_PID 2>/dev/null",
        "echo 'Server stopped. Waiting for GPU memory to free...'",
        "sleep 30",
        "echo 'Done.'",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=4, help="Number of fill points per gap (default: 4)")
    parser.add_argument("--dry-run", action="store_true", help="Print scripts without writing files")
    args = parser.parse_args()

    base = Path(".")

    # Collect data: {(dir_path, tp): [point, ...]}
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for d in sorted(base.iterdir()):
        if not d.is_dir():
            continue
        for logfile in sorted(d.glob("tp*-fp8-rr*.log")):
            m = FNAME_RE.match(logfile.name)
            if not m:
                continue
            tp = int(m.group(1))
            if tp not in (4, 8):
                continue
            rec = parse_log(logfile)
            if rec:
                groups[(d, tp)].append(rec)

    if not groups:
        print("No tp4/tp8 log files found in subdirectories.")
        return

    for (d, tp), points in sorted(groups.items(), key=lambda x: (x[0][0].name, x[0][1])):
        gap = find_biggest_jump_gap(points)
        if gap is None:
            continue
        lo, hi = gap
        existing = {p["rps"] for p in points}
        rates = fill_rates(lo, hi, args.n, existing)
        if not rates:
            print(f"{d.name}/tp{tp}: no new rates to fill (gap {lo}→{hi} already dense)")
            continue

        # infer input length from dir name
        m_in = re.search(r"input(\d+)", d.name)
        input_len = int(m_in.group(1)) if m_in else 1024

        pts_sorted = sorted(points, key=lambda p: p["rps"])
        lo_pt = next(p for p in pts_sorted if p["rps"] == lo)
        hi_pt = next(p for p in pts_sorted if p["rps"] == hi)

        print(f"\n{d.name}/tp{tp}:")
        print(f"  Biggest jump: RPS {lo} ({lo_pt['mean_ttft']:.0f} ms) → RPS {hi} ({hi_pt['mean_ttft']:.0f} ms)")
        print(f"  New rates to measure: {rates}")

        dp2 = "-dp2" in d.name
        script_content = make_script(tp, input_len, rates, d, dp2)
        script_name = f"bench_knee_tp{tp}.sh"

        if args.dry_run:
            print(f"  --- {d / script_name} ---")
            print(script_content)
        else:
            out = d / script_name
            out.write_text(script_content)
            out.chmod(0o755)
            print(f"  Written: {out}")


if __name__ == "__main__":
    main()
