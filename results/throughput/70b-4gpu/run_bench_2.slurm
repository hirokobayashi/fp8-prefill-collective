#!/bin/bash
#SBATCH --job-name=tune_4gpu
#SBATCH --gres=gpu:8            # 4枚だけ確保
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --output=tune_4gpu_%j.log
#SBATCH --time=02:00:00

# 設定
CONTAINER_IMAGE="vllm-container.sqsh"
CONTAINER_MOUNTS="/data:/data"
MODEL="meta-llama/Llama-3.3-70B-Instruct"

# 4GPU構成の場合、入力長によって挙動が変わる可能性が高いので
# "中くらい(2048)" と "重め(4096)" の2点で確認します
#INPUT_LENS=(2048 4096)
INPUT_LENS=(4096)
NUM_PROMPTS=3000

# 比較するパラメータ (max-num-seqs)
# 4GPUに分割するので、メモリには余裕があるはず。
# デフォルト(256) から、一気に増やしてみます。
#MAX_SEQS_LIST=(256 512 1024)
MAX_SEQS_LIST=(2048)

echo "Job started on $(hostname)"

# ★重要: GPUトポロジーの固定
# 0,1,2,3 のように連続したIDを割り当てることで、
# NVSwitchの通信効率を最大化します。
export CUDA_VISIBLE_DEVICES=0,1,2,3

echo "=== Tuning 4GPU (TP=4) Performance ==="

for len in "${INPUT_LENS[@]}"; do
    for seq in "${MAX_SEQS_LIST[@]}"; do
        echo "--------------------------------------------------"
        echo "Input Len: $len | Max Seqs: $seq"
        echo "--------------------------------------------------"
        
        srun --container-image="$CONTAINER_IMAGE" \
             --container-mounts="$CONTAINER_MOUNTS" \
             vllm bench throughput \
             --model $MODEL \
             --input-len $len \
             --output-len 10 \
             --num-prompts $NUM_PROMPTS \
             --tensor-parallel-size 4 \
             --quantization fp8 \
             --trust-remote-code \
             --max-num-seqs $seq \
             --gpu-memory-utilization 0.90
        
        sleep 5
    done
done

echo "Job finished"