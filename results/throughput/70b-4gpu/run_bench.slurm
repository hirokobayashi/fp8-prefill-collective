#!/bin/bash
#SBATCH --job-name=vllm-bench
#SBATCH --gres=gpu:8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --output=bench_%j.log
#SBATCH --error=bench_%j.err
#SBATCH --time=02:00:00

# ==========================================
# 設定
# ==========================================
# コンテナ設定
CONTAINER_IMAGE="vllm-container.sqsh"
CONTAINER_MOUNTS="/data:/data"

# モデル
MODEL="meta-llama/Llama-3.3-70B-Instruct"
# 入力長
INPUT_LENGTHS=(512 1024 2048 4096 8192)
# リクエスト数
NUM_PROMPTS=2000

# ==========================================
# 実行
# ==========================================
echo "Job started on $(hostname)"

# --- 1. BF16 計測 ---
echo "=== Starting BF16 Benchmark ==="
for i in "${INPUT_LENGTHS[@]}"; do
    echo "Processing BF16 | Input Length: $i"
    
    # 修正: 'benchmark' -> 'bench'
    srun --container-image="$CONTAINER_IMAGE" \
         --container-mounts="$CONTAINER_MOUNTS" \
         vllm bench throughput \
         --model $MODEL \
         --input-len $i \
         --output-len 10 \
         --num-prompts $NUM_PROMPTS \
         --tensor-parallel-size 4 \
         --dtype bfloat16 \
         --trust-remote-code
    
    sleep 5
done

# --- 2. FP8 計測 ---
echo "=== Starting FP8 Benchmark ==="
for i in "${INPUT_LENGTHS[@]}"; do
    echo "Processing FP8 | Input Length: $i"
    
    # 修正: 'benchmark' -> 'bench'
    srun --container-image="$CONTAINER_IMAGE" \
         --container-mounts="$CONTAINER_MOUNTS" \
         vllm bench throughput \
         --model $MODEL \
         --input-len $i \
         --output-len 10 \
         --num-prompts $NUM_PROMPTS \
         --tensor-parallel-size 4 \
         --quantization fp8 \
         --trust-remote-code
    
    sleep 5
done

echo "Job finished"
