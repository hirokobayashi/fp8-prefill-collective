#!/usr/bin/env python3
"""Parse vLLM throughput benchmark logs and print a summary table."""

import re
import sys
from pathlib import Path

SECTION_RE = re.compile(r"=== Starting (.+?) Benchmark ===")
PROCESSING_RE = re.compile(r"Processing (.+?) \| Input Length: (\d+)(?:\s*\| Output Length: (\d+))?")
THROUGHPUT_RE = re.compile(
    r"Throughput: ([\d.]+) requests/s, ([\d.]+) total tokens/s, ([\d.]+) output tokens/s"
)


def parse_log(path: Path) -> list[dict]:
    records = []
    current_section = None
    current_input_len = None
    current_output_len = None

    with open(path) as f:
        for line in f:
            m = SECTION_RE.search(line)
            if m:
                current_section = m.group(1)
                current_input_len = None
                continue

            m = PROCESSING_RE.search(line)
            if m:
                current_section = m.group(1)
                current_input_len = int(m.group(2))
                current_output_len = int(m.group(3)) if m.group(3) else None
                continue

            m = THROUGHPUT_RE.search(line)
            if m and current_section is not None:
                records.append(
                    {
                        "config": current_section,
                        "input_len": current_input_len,
                        "output_len": current_output_len,
                        "req_s": float(m.group(1)),
                        "total_tok_s": float(m.group(2)),
                        "out_tok_s": float(m.group(3)),
                    }
                )

    return records


def average_records(records: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for r in records:
        key = (r["config"], r["input_len"], r.get("output_len"))
        groups.setdefault(key, []).append(r)
    averaged = []
    for (config, input_len, output_len), group in groups.items():
        n = len(group)
        averaged.append({
            "config": config,
            "input_len": input_len,
            "output_len": output_len,
            "req_s": sum(r["req_s"] for r in group) / n,
            "total_tok_s": sum(r["total_tok_s"] for r in group) / n,
            "out_tok_s": sum(r["out_tok_s"] for r in group) / n,
            "runs": n,
        })
    return averaged


def print_table(records: list[dict], label: str) -> None:
    if not records:
        return
    print(f"\n{'='*70}")
    print(f"  {label}")
    print(f"{'='*70}")
    has_output_len = any(r.get("output_len") is not None for r in records)
    has_multi_runs = any(r.get("runs", 1) > 1 for r in records)
    runs_label = f" (avg of {records[0]['runs']} runs)" if has_multi_runs else ""
    if has_output_len:
        print(f"{'Config':<35} {'InputLen':>8} {'OutputLen':>9} {'Req/s':>8} {'TotalTok/s':>12} {'OutTok/s':>10}{runs_label}")
        print(f"{'-'*35} {'-'*8} {'-'*9} {'-'*8} {'-'*12} {'-'*10}")
        for r in records:
            input_len = str(r["input_len"]) if r["input_len"] is not None else "?"
            output_len = str(r["output_len"]) if r.get("output_len") is not None else "?"
            print(f"{r['config']:<35} {input_len:>8} {output_len:>9} {r['req_s']:>8.2f} {r['total_tok_s']:>12.2f} {r['out_tok_s']:>10.2f}")
    else:
        print(f"{'Config':<35} {'InputLen':>8} {'Req/s':>8} {'TotalTok/s':>12} {'OutTok/s':>10}{runs_label}")
        print(f"{'-'*35} {'-'*8} {'-'*8} {'-'*12} {'-'*10}")
        for r in records:
            input_len = str(r["input_len"]) if r["input_len"] is not None else "?"
            print(f"{r['config']:<35} {input_len:>8} {r['req_s']:>8.2f} {r['total_tok_s']:>12.2f} {r['out_tok_s']:>10.2f}")


def main() -> None:
    paths = [Path(p) for p in sys.argv[1:]] if len(sys.argv) > 1 else sorted(Path(".").glob("bench_*.log"))

    if not paths:
        print("No log files found. Pass log file paths as arguments or run from the bench directory.")
        sys.exit(1)

    all_records = []
    for path in paths:
        if not path.exists():
            print(f"Warning: {path} not found, skipping.")
            continue
        all_records.extend(parse_log(path))

    if not all_records:
        print("No results found in log files.")
        sys.exit(1)

    label = paths[0].name if len(paths) == 1 else f"{len(paths)} runs averaged"
    print_table(average_records(all_records), label)


if __name__ == "__main__":
    main()
