#!/usr/bin/env python3
"""Two-pass serving sweep generator.

Pass 1 — rough sweep:
  Reads FP8 max throughput from the 70b / 70b-2x4gpu benchmark logs,
  generates a coarse RPS sweep (~60 s/point) to locate the saturation region.

  python gen_sweep.py rough --config tp8    --input-len 2048
  python gen_sweep.py rough --config tp4dp2 --input-len 2048

Pass 2 — detail sweep:
  Reads the rough results written by pass 1, detects the transition region,
  and generates a fine-grained 120 s/point sweep around it.

  python gen_sweep.py detail --config tp8    --input-len 2048
  python gen_sweep.py detail --config tp4dp2 --input-len 2048

Generated files (all placed in the serving/ working directory):
  rough_{config}_{input_len}.sh           — inner script (server + bench)
  run_rough_{config}_{input_len}_srun.sh  — srun launcher
  detail_{config}_{input_len}.sh
  run_detail_{config}_{input_len}_srun.sh
"""

import argparse
import re
import sys
from pathlib import Path

# ── paths ──────────────────────────────────────────────────────────────────
BASE          = Path(__file__).parent.parent          # isc_bench/
SERVING_DIR   = Path(__file__).parent                 # isc_bench/serving/
TP8_LOG_DIR   = BASE / "70b"
TP4DP2_LOG_DIR = BASE / "70b-2x4gpu"
MODEL         = "meta-llama/Llama-3.3-70B-Instruct"
IMAGE         = "vllm-container.sqsh"
MOUNTS        = "/data:/data"
PARTITION     = "debug"

# ── regex ──────────────────────────────────────────────────────────────────
PROC_RE  = re.compile(r"Processing FP8.*Input Length:\s*(\d+)")
TPUT_RE  = re.compile(r"Throughput:\s*([\d.]+)\s*requests/s")
MEAN_RE  = re.compile(r"Mean TTFT \(ms\):\s*([\d.]+)")
FNAME_RE = re.compile(r"tp(\d+)-fp8-rr([\d.]+)\.log")


# ── throughput parsing ──────────────────────────────────────────────────────

def parse_tp8_throughput(input_len: int) -> float | None:
    """Return max FP8 req/s for tp8 at input_len (from 70b/ bench logs)."""
    best = None
    for logfile in TP8_LOG_DIR.glob("bench_*.log"):
        text = logfile.read_text(errors="ignore")
        current_len = None
        for line in text.splitlines():
            m = PROC_RE.search(line)
            if m:
                current_len = int(m.group(1))
            tm = TPUT_RE.search(line)
            if tm and current_len == input_len:
                v = float(tm.group(1))
                if best is None or v > best:
                    best = v
    return best


def parse_tp4dp2_throughput(input_len: int) -> float | None:
    """Return estimated FP8 req/s for tp4dp2 at input_len.

    Uses per-instance logs in 70b-2x4gpu/logs_scaleout_<len>/ (×2 for DP).
    Falls back to scaling from input-512 data if the specific length is absent.
    """
    def _read_dir(d: Path) -> float | None:
        """Sum throughput across all gpu_*.log in a directory (both instances)."""
        total = None
        for f in sorted(d.glob("gpu_*.log")):
            m = TPUT_RE.search(f.read_text(errors="ignore"))
            if m:
                total = (total or 0.0) + float(m.group(1))
        return total

    # Try exact directory for this input length
    exact_dir = TP4DP2_LOG_DIR / f"logs_scaleout_{input_len}"
    if exact_dir.is_dir():
        v = _read_dir(exact_dir)
        if v:
            return v

    # Fall back: scale from the 512-token measurement
    ref_dir = TP4DP2_LOG_DIR / "logs_scaleout_512"
    if ref_dir.is_dir():
        ref_tput = _read_dir(ref_dir)
        if ref_tput:
            return ref_tput * (512 / input_len)

    return None


def get_max_rps(config: str, input_len: int, manual: float | None) -> float:
    if manual:
        return manual
    if config == "tp8":
        v = parse_tp8_throughput(input_len)
    else:
        v = parse_tp4dp2_throughput(input_len)
    if v is None:
        sys.exit(
            f"Could not determine max throughput for {config} input-len={input_len}. "
            "Use --max-rps to specify it manually."
        )
    print(f"  detected max throughput for {config} input-{input_len}: {v:.2f} req/s")
    return v


# ── script generation helpers ───────────────────────────────────────────────

def server_args(config: str) -> str:
    base = (
        f"    --port 8000 \\\n"
        f"    --gpu-memory-utilization 0.9 \\\n"
        f"    --trust-remote-code \\\n"
        f"    --quantization fp8 \\\n"
        f"    --disable-log-requests \\\n"
        f"    --disable-uvicorn-access-log \\\n"
        f"    --no-enable-prefix-caching"
    )
    if config == "tp8":
        return f"    --tensor-parallel-size 8 \\\n" + base
    else:
        return f"    --tensor-parallel-size 4 \\\n    --data-parallel-size 2 \\\n" + base


def tp_str(config: str) -> str:
    return "tp8" if config == "tp8" else "tp4"


def subdir(config: str, input_len: int) -> str:
    suffix = "-dp2" if config == "tp4dp2" else ""
    return f"input{input_len}{suffix}"


def write_srun(script_name: str, inner_path: Path, label: str) -> Path:
    srun_path = SERVING_DIR / f"run_{script_name}_srun.sh"
    srun_path.write_text(
        f"#!/bin/bash\n"
        f"PARTITION=\"{PARTITION}\"\n"
        f"GPUS=8; CPUS=32\n"
        f"IMAGE=\"{IMAGE}\"\n"
        f"MOUNTS=\"{MOUNTS}\"\n"
        f"SCRIPT_DIR=\"$(cd \"$(dirname \"$0\")\" && pwd)\"\n"
        f"echo \"{label}...\"\n"
        f"srun -p $PARTITION --gres=gpu:$GPUS --cpus-per-task=$CPUS \\\n"
        f"  --container-image=$IMAGE --container-mounts=$MOUNTS \\\n"
        f"  bash -c \"cd $SCRIPT_DIR && bash {inner_path.relative_to(SERVING_DIR)}\"\n"
    )
    srun_path.chmod(0o755)
    return srun_path


# ── pass 1: rough sweep ──────────────────────────────────────────────────────

ROUGH_FRACTIONS = [0.10, 0.22, 0.36, 0.50, 0.62, 0.73, 0.83, 0.92]
ROUGH_DURATION  = 60   # seconds per point
ROUGH_COOLDOWN  = 30   # seconds between points


def rough_rps_points(max_rps: float) -> list[float]:
    pts = []
    for f in ROUGH_FRACTIONS:
        raw = max_rps * f
        # Round to nearest 0.5 if < 10, else nearest 1
        if raw < 10:
            r = round(raw * 2) / 2
        else:
            r = round(raw)
        if r > 0 and (not pts or r != pts[-1]):
            pts.append(r)
    return pts


def cmd_rough(config: str, input_len: int, args) -> None:
    max_rps = get_max_rps(config, input_len, args.max_rps)
    rps_pts = rough_rps_points(max_rps)
    tp = tp_str(config)
    sd = subdir(config, input_len)
    rough_out_dir = f"{sd}/rough"

    print(f"  rough RPS points: {rps_pts}")

    lines = [
        "#!/bin/bash",
        f"# Rough sweep for {sd} {config.upper()} — locates the saturation region.",
        f"# Max throughput estimate: {max_rps:.2f} req/s  →  {len(rps_pts)} coarse points",
        f"MODEL=\"{MODEL}\"",
        "",
        f"vllm serve $MODEL \\",
        server_args(config) + " &",
        "SERVER_PID=$!",
        "",
        "echo 'Waiting for server...'",
        "until curl -sf http://localhost:8000/health > /dev/null 2>&1; do sleep 5; done",
        "echo 'Server ready.'",
        "",
        f"mkdir -p {rough_out_dir}",
        "",
    ]

    for rr in rps_pts:
        np = max(1, int(rr * ROUGH_DURATION + 0.5))
        lines += [
            f"echo 'RPS={rr}'",
            f"vllm bench serve \\",
            f"    --model $MODEL --backend vllm \\",
            f"    --dataset-name random --num-prompts {np} \\",
            f"    --random-input-len {input_len} --random-output-len 10 \\",
            f"    --request-rate {rr} --seed 8190870 \\",
            f"    |& tee {rough_out_dir}/{tp}-fp8-rr{rr}.log",
            f"sleep {ROUGH_COOLDOWN}",
            "",
        ]

    lines += [
        "kill $SERVER_PID",
        "wait $SERVER_PID 2>/dev/null",
        "echo 'Server stopped.'",
        "sleep 20",
        "echo 'Rough sweep done.'",
    ]

    script_name = f"rough_{config}_{input_len}"
    inner_path = SERVING_DIR / f"{script_name}.sh"
    inner_path.write_text("\n".join(lines) + "\n")
    inner_path.chmod(0o755)

    srun_path = write_srun(
        script_name, inner_path,
        f"Rough sweep {sd} {config} ({len(rps_pts)} pts × {ROUGH_DURATION}s)"
    )
    print(f"  written: {inner_path.name}  {srun_path.name}")


# ── pass 2: detail sweep ─────────────────────────────────────────────────────

N_DETAIL     = 10
DETAIL_DUR   = 120
DETAIL_COOL  = 60


def detect_knee(rps_ttft: list[tuple[float, float]]) -> tuple[float, float]:
    """Return (knee_lo, knee_hi) RPS range where TTFT transitions sharply.

    Strategy: find the consecutive pair with the largest absolute TTFT jump,
    then widen that window by 1 step on each side.
    """
    if len(rps_ttft) < 2:
        raise ValueError("Need at least 2 rough points to detect knee.")

    sorted_pts = sorted(rps_ttft, key=lambda x: x[0])
    # Find steepest jump (absolute, not normalised)
    best_idx = max(range(len(sorted_pts) - 1),
                   key=lambda i: sorted_pts[i+1][1] - sorted_pts[i][1])

    lo_idx = max(0, best_idx - 1)
    hi_idx = min(len(sorted_pts) - 1, best_idx + 2)
    return sorted_pts[lo_idx][0], sorted_pts[hi_idx][0]


def detail_rps_points(knee_lo: float, knee_hi: float) -> list[float]:
    """N_DETAIL evenly spaced points from 0.8*knee_lo to 1.15*knee_hi."""
    lo = knee_lo * 0.80
    hi = knee_hi * 1.15
    step = (hi - lo) / (N_DETAIL - 1)
    pts = []
    for i in range(N_DETAIL):
        raw = lo + i * step
        r = round(raw * 10) / 10   # 1-decimal precision
        if not pts or r != pts[-1]:
            pts.append(r)
    return pts


def cmd_detail(config: str, input_len: int, args) -> None:
    tp = tp_str(config)
    sd = subdir(config, input_len)
    rough_dir = SERVING_DIR / sd / "rough"

    if not rough_dir.is_dir():
        sys.exit(f"Rough results directory not found: {rough_dir}\nRun pass 1 first.")

    # Parse rough results
    rps_ttft: list[tuple[float, float]] = []
    for logf in rough_dir.glob(f"{tp}-fp8-rr*.log"):
        m = FNAME_RE.search(logf.name)
        if not m:
            continue
        rr = float(m.group(2))
        text = logf.read_text(errors="ignore")
        mm = MEAN_RE.search(text)
        if mm:
            rps_ttft.append((rr, float(mm.group(1))))

    if not rps_ttft:
        sys.exit(f"No parseable rough logs found in {rough_dir}")

    rps_ttft.sort()
    print(f"  rough results ({len(rps_ttft)} points):")
    for rr, ttft in rps_ttft:
        print(f"    rps={rr:6.1f}  mean_ttft={ttft:.1f} ms")

    knee_lo, knee_hi = detect_knee(rps_ttft)
    print(f"  detected knee region: rps {knee_lo:.1f} – {knee_hi:.1f} req/s")

    rps_pts = detail_rps_points(knee_lo, knee_hi)
    print(f"  detail RPS points: {rps_pts}")

    lines = [
        "#!/bin/bash",
        f"# Detail sweep for {sd} {config.upper()} — fine-grained around saturation knee.",
        f"# Knee region: {knee_lo:.1f}–{knee_hi:.1f} req/s",
        f"MODEL=\"{MODEL}\"",
        "",
        f"vllm serve $MODEL \\",
        server_args(config) + " &",
        "SERVER_PID=$!",
        "",
        "echo 'Waiting for server...'",
        "until curl -sf http://localhost:8000/health > /dev/null 2>&1; do sleep 5; done",
        "echo 'Server ready.'",
        "",
    ]

    for rr in rps_pts:
        np = max(1, int(rr * DETAIL_DUR + 0.5))
        out = f"{sd}/{tp}-fp8-rr{rr}.log"
        lines += [
            f"echo 'RPS={rr}'",
            f"vllm bench serve \\",
            f"    --model $MODEL --backend vllm \\",
            f"    --dataset-name random --num-prompts {np} \\",
            f"    --random-input-len {input_len} --random-output-len 10 \\",
            f"    --request-rate {rr} --seed 8190870 \\",
            f"    |& tee {out}",
            f"sleep {DETAIL_COOL}",
            "",
        ]

    lines += [
        "kill $SERVER_PID",
        "wait $SERVER_PID 2>/dev/null",
        "echo 'Server stopped.'",
        "sleep 30",
        "echo 'Detail sweep done.'",
    ]

    script_name = f"detail_{config}_{input_len}"
    inner_path = SERVING_DIR / f"{script_name}.sh"
    inner_path.write_text("\n".join(lines) + "\n")
    inner_path.chmod(0o755)

    srun_path = write_srun(
        script_name, inner_path,
        f"Detail sweep {sd} {config} ({len(rps_pts)} pts × {DETAIL_DUR}s)"
    )
    print(f"  written: {inner_path.name}  {srun_path.name}")


# ── CLI ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", choices=["tp8", "tp4dp2"], required=True,
                        help="tp8 = TP=8 (70b dir)  |  tp4dp2 = TP=4 DP=2 (70b-2x4gpu dir)")
    common.add_argument("--input-len", type=int, required=True,
                        help="Random input length in tokens (e.g. 1024, 2048, 4096)")

    r = sub.add_parser("rough", parents=[common],
                       help="Generate rough-sweep scripts from throughput logs")
    r.add_argument("--max-rps", type=float, default=None,
                   help="Override auto-detected max throughput (req/s)")

    sub.add_parser("detail", parents=[common],
                   help="Generate detail-sweep scripts from rough results")

    args = p.parse_args()

    import os
    os.chdir(SERVING_DIR)

    print(f"mode={args.mode}  config={args.config}  input_len={args.input_len}")
    if args.mode == "rough":
        cmd_rough(args.config, args.input_len, args)
    else:
        cmd_detail(args.config, args.input_len, args)


if __name__ == "__main__":
    main()
