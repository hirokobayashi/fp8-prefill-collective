#!/bin/bash
#SBATCH --job-name=scaleout-verify
#SBATCH --nodes=1
#SBATCH --output=scaleout_%j.log
#SBATCH --time=01:00:00

# ==========================================
CONTAINER_IMAGE="vllm-container.sqsh"
CONTAINER_MOUNTS="/data:/data"
MODEL="meta-llama/Llama-Guard-3-8B"

INPUT_LEN=2048
NUM_PROMPTS=3000

echo "Job started on $(hostname)"
echo "Starting 8 parallel instances of 8B model..."

mkdir -p logs_scaleout

# ==========================================
for GPU_ID in {0..7}; do
    (
        LOG_FILE="logs_scaleout/gpu_${GPU_ID}.log"
        
        echo "Launching task on GPU ${GPU_ID} > ${LOG_FILE}"
        
        
        srun --exclusive -n 1 --gres=gpu:1 \
             --container-image="$CONTAINER_IMAGE" \
             --container-mounts="$CONTAINER_MOUNTS" \
             vllm bench throughput \
             --model $MODEL \
             --input-len $INPUT_LEN \
             --output-len 10 \
             --num-prompts $NUM_PROMPTS \
             --tensor-parallel-size 1 \
             --quantization fp8 \
             --trust-remote-code \
             > "$LOG_FILE" 2>&1
    ) &
done

wait

echo "All 8 instances finished."

# ==========================================
echo "=== Summary of Scale-out Performance ==="
TOTAL_THROUGHPUT=0

for GPU_ID in {0..7}; do
    LOG_FILE="logs_scaleout/gpu_${GPU_ID}.log"
    
    VAL=$(grep "Throughput:" "$LOG_FILE" | head -n 1 | awk '{print $2}')
    
    if [ -z "$VAL" ]; then
        VAL=0
    fi
    
    echo "GPU ${GPU_ID}: $VAL req/s"
    TOTAL_THROUGHPUT=$(echo "$TOTAL_THROUGHPUT + $VAL" | bc)
done

echo "----------------------------------------"
echo "Total Node Throughput: $TOTAL_THROUGHPUT req/s"
echo "Job finished"
