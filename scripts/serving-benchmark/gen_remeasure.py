#!/usr/bin/env python3
"""Generate re-measurement scripts for the 3 key data points per config.

Each script starts the server, runs each rate point 3 times with cooldowns,
and saves logs as remeasure/tp{N}-fp8-rr{R}-r{K}.log.
"""

from pathlib import Path

MODEL = "meta-llama/Llama-3.3-70B-Instruct"
DURATION_S = 120
OUTPUT_LEN = 10
SEED = 8190870
N_RUNS = 3
COOLDOWN_BETWEEN_RUNS = 60    # seconds between repeated runs of same rate
COOLDOWN_BETWEEN_RATES = 90   # seconds between different rates
GPU_FREE_WAIT = 30            # seconds after server kill

# (dir, tp, dp2, [rates])
CONFIGS = [
    ("input1024",     8, False, [16,   28,   32  ]),
    ("input1024-dp2", 4, True,  [4,    36,   40  ]),
    ("input2048",     8, False, [4,    14,   16  ]),
    ("input2048-dp2", 4, True,  [4,    14,   16  ]),
    ("input4096",     8, False, [2,    7.2,  8   ]),
    ("input4096-dp2", 4, True,  [2,    9.2,  10  ]),
]


def make_script(d: str, tp: int, dp2: bool, rates: list) -> str:
    log_dir = f"{d}/remeasure"
    rate_str = " ".join(str(r) for r in rates)

    server_lines = [
        "# --- Start server ---",
        "vllm serve $MODEL \\",
        "    --port 8000 \\",
        "    --gpu-memory-utilization 0.9 \\",
        "    --trust-remote-code \\",
        f"    --tensor-parallel-size {tp} \\",
        "    --quantization fp8 \\",
        "    --disable-log-requests \\",
        "    --disable-uvicorn-access-log \\",
    ]
    if dp2:
        server_lines += [
            "    --no-enable-prefix-caching \\",
            "    --data-parallel-size 2 &",
        ]
    else:
        server_lines.append("    --no-enable-prefix-caching &")
    server_lines += ["SERVER_PID=$!", ""]

    lines = [
        "#!/bin/bash",
        f"# Re-measure key points: {d} TP={tp}" + (" DP=2" if dp2 else ""),
        f"# Rates: {rate_str}  |  {N_RUNS} runs each  |  ~{DURATION_S}s per run",
        f"MODEL=\"{MODEL}\"",
        f"mkdir -p {log_dir}",
        "",
    ] + server_lines + [
        "# --- Wait for server ---",
        "echo 'Waiting for server...'",
        "until curl -sf http://localhost:8000/health > /dev/null 2>&1; do",
        "    sleep 5",
        "done",
        "echo 'Server ready.'",
        "",
        "# --- Re-measure ---",
        f"for rr in {rate_str}; do",
        f"    num_prompts=$(awk \"BEGIN {{printf \\\"%d\\\", int($rr * {DURATION_S} + 0.5)}}\")",
        f"    for run in $(seq 1 {N_RUNS}); do",
        f"        echo \"  RPS=$rr  run $run/{N_RUNS}\"",
        f"        vllm bench serve \\",
        f"            --model $MODEL \\",
        f"            --backend vllm \\",
        f"            --dataset-name random \\",
        f"            --num-prompts $num_prompts \\",
        f"            --random-input-len {d.split('/')[0].replace('input','').replace('-dp2','')} \\",
        f"            --random-output-len {OUTPUT_LEN} \\",
        f"            --request-rate $rr \\",
        f"            --seed {SEED} |& tee {log_dir}/tp{tp}-fp8-rr${{rr}}-r${{run}}.log",
        f"        echo 'Cooling down...'",
        f"        sleep {COOLDOWN_BETWEEN_RUNS}",
        f"    done",
        f"    sleep {COOLDOWN_BETWEEN_RATES - COOLDOWN_BETWEEN_RUNS}",
        f"done",
        "",
        "# --- Stop server ---",
        "kill $SERVER_PID",
        "wait $SERVER_PID 2>/dev/null",
        f"echo 'Server stopped. Waiting for GPU memory to free...'",
        f"sleep {GPU_FREE_WAIT}",
        "echo 'Done.'",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    master_lines = [
        "#!/bin/bash",
        "# Run all re-measurement scripts sequentially.",
        "# Run from the serving/ directory inside an interactive SLURM session.",
        "set -e",
        "",
        "SCRIPTS=(",
    ]

    for d, tp, dp2, rates in CONFIGS:
        # Extract input_len for the --random-input-len arg (fix the f-string issue)
        input_len = int(d.replace("input", "").replace("-dp2", ""))
        script_content = make_script(d, tp, dp2, rates)
        # Fix the input_len substitution — replace the broken f-string
        script_content = script_content.replace(
            f"--random-input-len {d.split('/')[0].replace('input','').replace('-dp2','')}",
            f"--random-input-len {input_len}"
        )

        Path(d).mkdir(exist_ok=True)
        script_name = f"remeasure_tp{tp}.sh"
        script_path = Path(d) / script_name
        script_path.write_text(script_content)
        script_path.chmod(0o755)
        print(f"Written: {script_path}  (rates={rates})")
        master_lines.append(f"    {d}/{script_name}")

    master_lines += [
        ")",
        "",
        "TOTAL=${#SCRIPTS[@]}",
        "for i in \"${!SCRIPTS[@]}\"; do",
        '    script="${SCRIPTS[$i]}"',
        '    echo ""',
        '    echo "========================================================"',
        '    echo "  [$((i+1))/$TOTAL] $script"',
        '    echo "========================================================"',
        '    bash "$script"',
        "done",
        "",
        'echo ""',
        'echo "All re-measurements complete."',
    ]

    master = Path("run_all_remeasure.sh")
    master.write_text("\n".join(master_lines) + "\n")
    master.chmod(0o755)
    print(f"\nMaster script: {master}")


if __name__ == "__main__":
    main()
