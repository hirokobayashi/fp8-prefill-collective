#!/bin/bash
#SBATCH --job-name=tune_4gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --output=tune_4gpu_%j.log
#SBATCH --time=02:00:00

CONTAINER_IMAGE="vllm-container.sqsh"
CONTAINER_MOUNTS="/data:/data"
MODEL="meta-llama/Llama-3.3-70B-Instruct"

#INPUT_LENS=(2048 4096)
INPUT_LENS=(4096)
NUM_PROMPTS=3000

#MAX_SEQS_LIST=(256 512 1024)
MAX_SEQS_LIST=(2048)

echo "Job started on $(hostname)"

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
