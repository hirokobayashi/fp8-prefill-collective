#!/bin/bash
MODEL="meta-llama/Llama-3.3-70B-Instruct"

#REQUEST_RATE=(1 2 3 4 5 6 7 8) 

#REQUEST_RATE=(6 8 10 12 14 16 18)
#REQUEST_RATE=(3 4 5 6 7 8 9)
REQUEST_RATE=(10)

INPUT_LEN=1024

for i in "${REQUEST_RATE[@]}"; do
    vllm bench serve \
	 --model $MODEL \
	 --backend vllm \
	 --dataset-name random \
	 --num-prompts 500 \
	 --random-input-len $INPUT_LEN \
	 --random-output-len 10 \
	 --request-rate $i \
	 --seed 8190870 |& tee tp2-fp8-rr${i}.log

    sleep 5
done    
