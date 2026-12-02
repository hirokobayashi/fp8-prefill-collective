#!/bin/bash
#SBATCH --job-name=vllm-bench-1gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=bench_1gpu_%j.log
#SBATCH --error=bench_1gpu_%j.err
#SBATCH --time=02:00:00

# ==========================================
CONTAINER_IMAGE="vllm-container.sqsh"
CONTAINER_MOUNTS="/data:/data"

MODEL="meta-llama/Llama-3.2-3B-Instruct/"

INPUT_LENGTHS=(512 1024 2048 4096 8192)
NUM_PROMPTS=2000

# ==========================================
echo "Job started on $(hostname)"
echo "Target Model: $MODEL"

echo "=== Starting BF16 Benchmark (1GPU) ==="
for i in "${INPUT_LENGTHS[@]}"; do
    echo "Processing BF16 | Input Length: $i"
    
    srun --container-image="$CONTAINER_IMAGE" \
         --container-mounts="$CONTAINER_MOUNTS" \
         vllm bench throughput \
         --model $MODEL \
         --input-len $i \
         --output-len 10 \
         --num-prompts $NUM_PROMPTS \
         --tensor-parallel-size 1 \
         --dtype bfloat16 \
         --trust-remote-code
    
    sleep 5
done

echo "=== Starting FP8 Benchmark (1GPU) ==="
for i in "${INPUT_LENGTHS[@]}"; do
    echo "Processing FP8 | Input Length: $i"
    
    srun --container-image="$CONTAINER_IMAGE" \
         --container-mounts="$CONTAINER_MOUNTS" \
         vllm bench throughput \
         --model $MODEL \
         --input-len $i \
         --output-len 10 \
         --num-prompts $NUM_PROMPTS \
         --tensor-parallel-size 1 \
         --quantization fp8 \
         --trust-remote-code
    
    sleep 5
done

echo "Job finished"
