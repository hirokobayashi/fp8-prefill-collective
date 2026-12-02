#!/bin/bash
#SBATCH --job-name=scaleout-verify
#SBATCH --gres=gpu:8             # 8枚全部確保
#SBATCH --nodes=1
#SBATCH --ntasks=8               # 8タスク並列
#SBATCH --cpus-per-task=8        # CPUコアを分割 (重要)
#SBATCH --output=scaleout_%j.log
#SBATCH --time=01:00:00

# ==========================================
# 設定
# ==========================================
CONTAINER_IMAGE="vllm-container.sqsh"
CONTAINER_MOUNTS="/data:/data"
# 8Bモデルを使用 (Scale-outの本命)
MODEL="meta-llama/Llama-Guard-3-8B"

# 入力長 (比較しやすい2048に固定)
INPUT_LEN=2048
NUM_PROMPTS=3000

echo "Job started on $(hostname)"
echo "Starting 8 parallel instances of 8B model..."

# ログ保存用ディレクトリ
mkdir -p logs_scaleout

# ==========================================
# 8並列実行ループ
# ==========================================
# GPU ID 0番〜7番 に対して、同時にコマンドを投げます
for GPU_ID in {0..7}; do
    (
        # 各プロセスごとのログファイル名
        LOG_FILE="logs_scaleout/gpu_${GPU_ID}.log"
        
        echo "Launching task on GPU ${GPU_ID} > ${LOG_FILE}"
        
        # srun --exclusive でリソースを分割して実行
        # CUDA_VISIBLE_DEVICES は srun が --gres=gpu:1 に基づいて自動設定してくれることが多いですが
        # 念のため環境変数でも制御を意識します（コンテナ内動作による）
        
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
    # & をつけてバックグラウンドで走らせる
done

# 全てのプロセスが終わるのを待つ
wait

echo "All 8 instances finished."

# ==========================================
# 結果の集計
# ==========================================
echo "=== Summary of Scale-out Performance ==="
TOTAL_THROUGHPUT=0

for GPU_ID in {0..7}; do
    LOG_FILE="logs_scaleout/gpu_${GPU_ID}.log"
    # ログから requests/s を抽出 (grep)
    # ※ 実際のログ形式に合わせて調整が必要ですが、vllm bench output を探します
    # 例: "Throughput: 123.45 requests/s"
    
    VAL=$(grep "Throughput:" "$LOG_FILE" | head -n 1 | awk '{print $2}')
    
    if [ -z "$VAL" ]; then
        VAL=0
    fi
    
    echo "GPU ${GPU_ID}: $VAL req/s"
    # 足し算 (浮動小数点演算)
    TOTAL_THROUGHPUT=$(echo "$TOTAL_THROUGHPUT + $VAL" | bc)
done

echo "----------------------------------------"
echo "Total Node Throughput: $TOTAL_THROUGHPUT req/s"
echo "Job finished"
