#!/bin/bash
#SBATCH --job-name=vllm-bench-fp8kv
#SBATCH --gres=gpu:8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --output=bench_%j.log
#SBATCH --error=bench_%j.err
#SBATCH --time=01:00:00

CONTAINER_IMAGE="vllm-container.sqsh"
CONTAINER_MOUNTS="/data:/data"

MODEL="meta-llama/Llama-3.3-70B-Instruct"
INPUT_LEN=512
OUTPUT_LEN=512
NUM_PROMPTS=2000

COMPILATION_CONFIG='{"splitting_ops":[],"pass_config":{"enable_sp":true,"fuse_gemm_comms":true}}'

echo "Job started on $(hostname)"

# --- 1. BF16 + compilation-config (baseline for this comparison) ---
echo "=== Starting BF16+CompilationConfig Benchmark ==="
echo "Processing BF16+CompilationConfig | Input Length: $INPUT_LEN | Output Length: $OUTPUT_LEN"

srun --container-image="$CONTAINER_IMAGE" \
     --container-mounts="$CONTAINER_MOUNTS" \
     vllm bench throughput \
     --model $MODEL \
     --random-input-len $INPUT_LEN \
     --random-output-len $OUTPUT_LEN \
     --num-prompts $NUM_PROMPTS \
     --tensor-parallel-size 8 \
     --trust-remote-code \
     --compilation-config "$COMPILATION_CONFIG"

sleep 5

# --- 2. BF16 + compilation-config + FP8 KV cache ---
echo "=== Starting BF16+CompilationConfig+FP8KV Benchmark ==="
echo "Processing BF16+CompilationConfig+FP8KV | Input Length: $INPUT_LEN | Output Length: $OUTPUT_LEN"

srun --container-image="$CONTAINER_IMAGE" \
     --container-mounts="$CONTAINER_MOUNTS" \
     vllm bench throughput \
     --model $MODEL \
     --random-input-len $INPUT_LEN \
     --random-output-len $OUTPUT_LEN \
     --num-prompts $NUM_PROMPTS \
     --tensor-parallel-size 8 \
     --trust-remote-code \
     --kv-cache-dtype fp8 \
     --compilation-config "$COMPILATION_CONFIG"

sleep 5

echo "Job finished"
