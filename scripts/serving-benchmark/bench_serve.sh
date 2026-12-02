#!/bin/bash
MODEL="meta-llama/Llama-3.3-70B-Instruct"

#REQUEST_RATE=(2 4 6 8 10 12 14 16)
#REQUEST_RATE=(12 16 20 24 28 32 36)
#REQUEST_RATE=(2 4 6 8 10)
#REQUEST_RATE=(1)
REQUEST_RATE=(6.5 7 7.5)
INPUT=4096

for i in "${REQUEST_RATE[@]}"; do
    vllm bench serve \
	 --model $MODEL \
	 --backend vllm \
	 --dataset-name random \
	 --num-prompts 500 \
	 --random-input-len $INPUT \
	 --random-output-len 10 \
	 --request-rate $i \
	 --seed 8190870 |& tee tp8-fp8-rr${i}.log

    sleep 5
done    
