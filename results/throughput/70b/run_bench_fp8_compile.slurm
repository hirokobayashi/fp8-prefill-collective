#!/bin/bash
#SBATCH --job-name=vllm-bench
#SBATCH --gres=gpu:8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --output=bench_%j.log
#SBATCH --error=bench_%j.err
#SBATCH --time=02:00:00

CONTAINER_IMAGE="vllm-container.sqsh"
CONTAINER_MOUNTS="/data:/data"

MODEL="meta-llama/Llama-3.3-70B-Instruct"
INPUT_LENGTHS=(512 1024 2048 4096 8192)
NUM_PROMPTS=2000

COMPILATION_CONFIG='{"splitting_ops":[],"pass_config":{"enable_sp":true,"fuse_gemm_comms":true}}'

echo "Job started on $(hostname)"

echo "=== Starting BF16 + Compilation Config Benchmark ==="
for i in "${INPUT_LENGTHS[@]}"; do
    echo "Processing BF16+CompilationConfig | Input Length: $i"

    srun --container-image="$CONTAINER_IMAGE" \
         --container-mounts="$CONTAINER_MOUNTS" \
         vllm bench throughput \
         --model $MODEL \
         --input-len $i \
         --output-len 10 \
         --num-prompts $NUM_PROMPTS \
         --tensor-parallel-size 8 \
         --trust-remote-code \
         --compilation-config "$COMPILATION_CONFIG"

    sleep 5
done

echo "Job finished"
