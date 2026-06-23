## How to get the nsys profile

1. Replace the  `vllm/benchmark/throughput.py` with `throughput.py` in this repo which has the cuda profiler API call

2. Profile by nsys

3. Analyze by `analyze_average_all_ranks.py`
