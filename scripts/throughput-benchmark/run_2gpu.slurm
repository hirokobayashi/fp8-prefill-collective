#!/bin/bash
#SBATCH --job-name=scaleout-verify
#SBATCH --gres=gpu:8
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=32
#SBATCH --output=scaleout_%j.log
#SBATCH --time=01:00:00

# ==========================================
# 設定
# ==========================================
CONTAINER_IMAGE="vllm-container.sqsh"
CONTAINER_MOUNTS="/data:/data"
# 70Bモデルを使用
MODEL="meta-llama/Llama-3.3-70B-Instruct"

#INPUT_LEN=512
INPUT_LEN=2048
#INPUT_LEN=4096
#INPUT_LEN=8192

NUM_PROMPTS=3000

DIR=logs_scaleout_${INPUT_LEN}
mkdir -p $DIR


for GPU_ID in {0..1}; do
    (
        LOG_FILE="${DIR}/gpu_${GPU_ID}.log"

        echo "Launching task on GPU ${GPU_ID} > ${LOG_FILE}"


        srun --exclusive -n 1 --gres=gpu:4 \
             --container-image="$CONTAINER_IMAGE" \
             --container-mounts="$CONTAINER_MOUNTS" \
             vllm bench throughput \
             --model $MODEL \
             --input-len $INPUT_LEN \
             --output-len 10 \
             --num-prompts $NUM_PROMPTS \
             --tensor-parallel-size 4 \
             --quantization fp8 \
             --trust-remote-code \
             > "$LOG_FILE" 2>&1
    ) &

done


wait

echo "All 2 instances finished."

echo "=== Summary of Scale-out Performance ==="
TOTAL_THROUGHPUT=0

for GPU_ID in {0..1}; do
    LOG_FILE="$DIR/gpu_${GPU_ID}.log"

    VAL=$(grep "Throughput:" "$LOG_FILE" | head -n 1 | awk '{print $2}')

    if [ -z "$VAL" ]; then
        VAL=0
    fi

    echo "GPU ${GPU_ID}: $VAL req/s"
    # 足し算 (浮動小数点演算)
    TOTAL_THROUGHPUT=$(echo "$TOTAL_THROUGHPUT + $VAL" | bc)
done

echo "----------------------------------------"
echo "INPUT LEN $INPUT_LEN"
echo "Total Node Throughput: $TOTAL_THROUGHPUT req/s"
echo "Job finished"
