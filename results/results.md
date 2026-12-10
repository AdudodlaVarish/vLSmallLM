# Results

| Optimization | Configuration | Result |
| --- | --- | --- |
| Preallocated KV cache with in-place writes | Llama 3.2 1B, FP16, RTX 4060 Laptop GPU, batch size 2, 1,024 prompt tokens per sequence, 32 decode steps | 23.245 → 21.706 ms per batched decode step vs. concatenation (6.6% lower, median of 3 warmed runs). Greedy tokens matched. |
