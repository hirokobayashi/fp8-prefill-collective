#!/bin/bash
#SBATCH --job-name=vllm-bench-1gpu
#SBATCH --gres=gpu:1                     # 変更点: GPUを1枚だけ確保
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8                # 変更点: CPUも少なめでOK（環境に合わせて調整）
#SBATCH --output=bench_1gpu_%j.log
#SBATCH --error=bench_1gpu_%j.err
#SBATCH --time=02:00:00

# ==========================================
# 設定
# ==========================================
CONTAINER_IMAGE="vllm-container.sqsh"
CONTAINER_MOUNTS="/data:/data"

# 変更点: 比較対象の8Bモデルのパスを指定してください
# ※以前の会話に出てきたパスを仮入れています
MODEL="meta-llama/Llama-3.2-1B-Instruct/"

# 入力長 (70B計測時と同じ条件にする)
INPUT_LENGTHS=(512 1024 2048 4096 8192)
# リクエスト数 (同じく2000で負荷をかける)
NUM_PROMPTS=2000

# ==========================================
# 実行
# ==========================================
echo "Job started on $(hostname)"
echo "Target Model: $MODEL"

# --- 1. BF16 計測 ---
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

# --- 2. FP8 計測 ---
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
