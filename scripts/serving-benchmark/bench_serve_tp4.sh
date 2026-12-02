#!/bin/bash
MODEL="meta-llama/Llama-3.3-70B-Instruct"

#REQUEST_RATE=(1 2 3 4 5 6 7 8) 

#REQUEST_RATE=(2 4 6 8 10 12 14 16) #input=2048 EDP=2

#REQUEST_RATE=(6 8 10 12 14 16 18 20)
#REQUEST_RATE=(12 16 20 24 28 32 36 40) #input1024 DP=2

#REQUEST_RATE=(1 2 3 4 5)
#REQUEST_RATE=(2 4 6 8 10) #INPUT=4096 DP=2

#INPUT_LEN=1024

REQUEST_RATE=(7 8.5 9)
INPUT_LEN=4096
#INPUT_LEN=2048

for i in "${REQUEST_RATE[@]}"; do
    vllm bench serve \
	 --model $MODEL \
	 --backend vllm \
	 --dataset-name random \
	 --num-prompts 500 \
	 --random-input-len $INPUT_LEN \
	 --random-output-len 10 \
	 --request-rate $i \
	 --seed 8190870 |& tee tp4-fp8-rr${i}.log

    sleep 5
done    
