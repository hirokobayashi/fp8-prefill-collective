MODEL="meta-llama/Llama-3.3-70B-Instruct"
TP=4

vllm serve $MODEL \
  --port 8000 \
  --gpu-memory-utilization 0.9 \
  --trust-remote-code \
  --tensor-parallel-size $TP \
  --disable-log-requests \
    --quantization fp8 \
    --disable-uvicorn-access-log \
    --no-enable-prefix-caching \
    --data-parallel-size 2


#
