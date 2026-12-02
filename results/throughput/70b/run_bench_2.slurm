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
#INPUT_LENGTHS=(512 1024 2048 4096 8192)
INPUT_LEN=2048
# リクエスト数
NUM_PROMPTS=2000

# 共通設定
COMMON_ARGS="--model $MODEL --num-prompts $NUM_PROMPTS --trust-remote-code --dtype bfloat16"
# ※FP8の場合はここに --quantization fp8 を追加

# ==========================================
# 1. 70Bモデル向けのチューニング (Batch Size攻め)
# ==========================================
# 狙い: 通信ボトルネックが本物なら、バッチを増やしても性能は頭打ちになるはず
# 逆に、これで伸びるなら「まだ本気出せてなかった」ことになるので、ポジティブな修正が可能

#MAX_SEQS_LIST=(256 512 1024)
MAX_SEQS_LIST=(2048)

echo "=== Starting BF16 Benchmark ==="
for seq in "${MAX_SEQS_LIST[@]}"; do
    echo "Benchmarking 70B | Max Seqs: $seq"
    srun --container-image="$CONTAINER_IMAGE" \
         --container-mounts="$CONTAINER_MOUNTS" \
	 vllm bench throughput \
         --model $MODEL \
         --input-len $INPUT_LEN \
         --output-len 10 \
         --num-prompts $NUM_PROMPTS \
         --tensor-parallel-size 8 \
         --trust-remote-code \
	 --dtype bfloat16 \
         --max-num-seqs $seq \
         --gpu-memory-utilization 0.90

    # 冷却用
    sleep 5
done


echo "=== Starting FP8 Benchmark ==="
for seq in "${MAX_SEQS_LIST[@]}"; do
    echo "Benchmarking 70B | Max Seqs: $seq"
    srun --container-image="$CONTAINER_IMAGE" \
         --container-mounts="$CONTAINER_MOUNTS" \
	 vllm bench throughput \
         --model $MODEL \
         --input-len $INPUT_LEN \
         --output-len 10 \
         --num-prompts $NUM_PROMPTS \
         --tensor-parallel-size 8 \
         --quantization fp8 \
         --trust-remote-code \
         --max-num-seqs $seq \
         --gpu-memory-utilization 0.90

    # 冷却用
    sleep 5
done
