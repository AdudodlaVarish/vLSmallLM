# KV cache results

In-place preallocation vs. concatenation (`df36cae`). Llama 3.2 1B, FP16, RTX 4060 Laptop GPU (8 GB).

Initial run at batch 2, 1,024 prompt tokens, and 32 decode steps went from 23.245 to 21.706 ms/step (6.6% lower).

Medians of three warmed decode runs per path in alternating order. Seeded prompts share prefill in 128-token chunks. All greedy tokens matched.

| Batch | Prompt tokens per sequence | Decode steps | Concat ms/step | Prealloc ms/step | Latency reduction |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 256 | 64 | 21.89 | 21.42 | +2.2% |
| 1 | 1,024 | 64 | 21.67 | 21.93 | -1.2% |
| 1 | 2,048 | 64 | 20.67 | 21.09 | -2.0% |
| 2 | 256 | 64 | 21.97 | 21.94 | +0.1% |
| 2 | 1,024 | 64 | 22.40 | 28.00 | -25.0% |
| 2 | 2,048 | 64 | 26.12 | 25.55 | +2.2% |
| 4 | 256 | 64 | 23.42 | 25.34 | -8.2% |
| 4 | 1,024 | 32 | 21.73 | 20.22 | +6.9% |
| 4 | 1,024 | 64 | 22.93 | 22.86 | +0.3% |
| 4 | 1,024 | 128 | 23.73 | 25.04 | -5.5% |
| 4 | 2,048 | 64 | 25.61 | 24.03 | +6.2% |
| 4 | 4,096 | 64 | 33.63 | 27.01 | +19.7% |
| 8 | 256 | 64 | 22.02 | 21.37 | +2.9% |
| 8 | 1,024 | 64 | 23.31 | 21.23 | +8.9% |
| 8 | 2,048 | 64 | 30.39 | 25.89 | +14.8% |
| 8 | 4,096 | 32 | 35.48 | 25.23 | +28.9% |
| 8 | 4,096 | 64 | 36.68 | 23.82 | +35.1% |
| 8 | 4,096 | 128 | 38.97 | 28.08 | +27.9% |
| 16 | 256 | 64 | 25.91 | 26.64 | -2.8% |
| 16 | 1,024 | 64 | 27.88 | 23.55 | +15.5% |
| 16 | 2,048 | 64 | 34.11 | 24.44 | +28.3% |

The batch 8 / 4,096 / 128 case was retried with one cache path resident at a time.
A seven-run repeat at batch 2 / 1,024 / 64 went from 24.53 to 21.84 ms/step (11.0% lower).

## Last-token logits

Same model, precision, and GPU. Medians of five warmed prefill runs per path with a preallocated cache. Greedy tokens matched.

| Batch | Prompt tokens per sequence | Prefill time (ms) | Logits (MiB) | Peak extra allocation (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 22.20 → 21.21 | 31.31 → 0.24 | 40.67 → 17.17 |
| 4 | 1,024 | 810.61 → 734.00 | 1,002.00 → 0.98 | 1,089.26 → 1,089.26 |

## Mixed-length batched decode

Same model, precision, and GPU. Two requests, 32 output tokens each, with separate prompt prefill. Medians of five warmed runs including prefill. Greedy tokens matched FIFO.

| Prompt lengths | FIFO (output tok/s) | Batched (output tok/s) | Speedup |
| --- | ---: | ---: | ---: |
| 128 and 1,024 | 58.35 | 97.12 | 1.66× |
| 512 and 2,048 | 44.03 | 63.58 | 1.44× |

## Two-slot scheduler

Same model, precision, and GPU. Three requests queued together with 128/1,024/384 prompt tokens and 32/12/24 output tokens. Five warmed runs. Greedy tokens matched FIFO (`3ee3842`).

| Scheduler | Median output tok/s | Median time to first token by request (ms) | Median p95 inter-token latency (ms) |
| --- | ---: | --- | ---: |
| FIFO | 55.70 | 19.95 / 651.33 / 878.92 | 17.18 |
| Two slots | 87.97 | 20.68 / 191.43 / 413.29 | 19.69 |

## Chunked prefill

Same model, precision, and GPU. A long prompt arrives after token 3 of a 128-token prompt. Output budgets are 32 and 16 tokens. Medians of five warmed runs. Greedy tokens matched.

| Long prompt length | Longest gap in active stream (ms) | New request time to first token (ms) | Output tok/s |
| ---: | ---: | ---: | ---: |
| 1,024 | 187.01 → 40.35 | 168.47 → 264.81 | 71.50 → 73.52 |
| 2,048 | 474.70 → 49.96 | 457.36 → 588.14 | 49.77 → 54.92 |

Arrows show whole-prompt prefill → 128-token chunks.

### Chunk-size sweep

Same model, precision, and GPU. The long prompt arrives after token 3 of a 128-token prompt. Output budgets are 72 and 16 tokens. Medians of five warmed runs per configuration in shuffled order. Throughput starts at the second arrival. Greedy tokens matched whole-prompt prefill in every run.

[Pareto frontier plot](prefill-pareto.png)

| Long prompt | Chunk tokens | Longest active-stream gap (ms) | New request TTFT (ms) | Output tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 32 | 33.00 | 871.75 | 59.46 |
| 1,024 | 64 | 35.25 | 448.21 | 68.45 |
| 1,024 | 128 | 41.35 | 262.86 | 72.44 |
| 1,024 | 256 | 60.63 | 189.38 | 73.73 |
| 1,024 | 512 | 105.20 | 168.62 | 73.36 |
| 1,024 | Whole | 189.00 | 172.74 | 71.96 |
| 2,048 | 32 | 33.95 | 1794.50 | 42.00 |
| 2,048 | 64 | 36.56 | 933.39 | 56.85 |
| 2,048 | 128 | 49.18 | 581.05 | 61.65 |
| 2,048 | 256 | 80.49 | 461.13 | 61.74 |
| 2,048 | 512 | 137.15 | 416.70 | 60.96 |
| 2,048 | 1,024 | 249.54 | 415.05 | 59.99 |
| 2,048 | Whole | 480.92 | 463.87 | 57.65 |

## Offline vLLM baseline

Same model, precision, and GPU. Both used PyTorch 2.14.0+cu132, identical seeded prompt token IDs, greedy decoding with fixed output lengths, and a 2,080-token context limit. The staggered request arrived after the first request emitted token 3. Two warmups and five timed runs per configuration. Greedy tokens matched across all runs.

Custom used 128-token chunks. Local vLLM checkout `c9f30c6ebc` (build `0.35.0rc1.dev834+g6f7845a96`) used at most two active sequences, FlashAttention, CUDA graphs, and prefix caching disabled. The vLLM token budget applies to the whole scheduler step.

| Prompt → output tokens | Engine | Output tok/s | TTFT by request (ms) | p95 inter-token gap (ms) | Longest gap in first stream (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| 128 → 64 | Custom | 69.63 | 19.88 | 15.57 | 16.48 |
| 128 → 64 | vLLM (2,048-token budget) | 87.80 | 21.84 | 11.88 | 12.40 |
| 128 → 64 | vLLM (128-token budget) | 88.13 | 21.97 | 11.81 | 12.22 |
| 1,024 → 64 | Custom | 58.88 | 167.97 | 16.22 | 16.88 |
| 1,024 → 64 | vLLM (2,048-token budget) | 76.97 | 109.59 | 12.14 | 12.63 |
| 1,024 → 64 | vLLM (128-token budget) | 73.41 | 149.97 | 12.04 | 12.80 |
| 128 → 64 + 2,048 → 32 | Custom | 71.98 | 20.18 / 585.21 | 39.71 | 48.79 |
| 128 → 64 + 2,048 → 32 | vLLM (2,048-token budget) | 101.10 | 22.10 / 255.85 | 12.20 | 221.78 |
| 128 → 64 + 2,048 → 32 | vLLM (128-token budget) | 110.99 | 21.06 / 339.13 | 19.43 | 20.38 |

The custom engine's project environment (PyTorch 2.15.0+cu132) produced 64.74, 57.20, and 68.88 output tok/s on the same three workloads.

[Benchmark runner](../benchmarks/compare_vllm.py)

## Single-request decode profile

Same model, precision, and GPU, with PyTorch 2.14.0+cu132. Batch size 1 with prefill excluded. Wall times are medians of five 32-step runs. Nsight Systems attributes GPU execution over 12 steps per prompt.

| Prompt tokens | Scheduler (ms/token) | Direct runner with token readback (ms/token) | Direct runner with tokens kept on GPU (ms/token) |
| ---: | ---: | ---: | ---: |
| 128 | 14.95 | 14.96 | 14.01 |
| 1,024 | 15.30 | 15.04 | 14.08 |

| GPU work | 128 tokens (ms/token) | 1,024 tokens (ms/token) |
| --- | ---: | ---: |
| MLP | 6.82 | 7.01 |
| Vocabulary projection | 2.22 | 2.27 |
| QKV and attention output projections | 1.46 | 1.48 |
| Attention scores and context | 0.16 | 0.40 |
| KV writes | 0.05 | 0.05 |
| Total GPU activity | 11.36 | 11.87 |

Each step launched 741 kernels. Replaying one fixed-shape decode with CUDA Graphs took 12.25 ms versus 13.85 ms eager, an 11.5% reduction. This microbenchmark held the token and cache position fixed.

### CUDA Graph replay with advancing positions

Same setup. One request, 64 autoregressive decode steps, one GPU-to-CPU token readback per step. Medians of five runs after two warmups. Prefill and graph capture are outside the timer.

| Prompt tokens | Current eager (ms/token) | Fixed-shape eager (ms/token) | Graph replay (ms/token) | Reduction vs. current |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 14.37 | 14.50 | 12.14 | 15.5% |
| 1,024 | 14.83 | 14.82 | 12.50 | 15.7% |

All greedy tokens matched. The GPU position advanced by 64 on each run, and the graph's KV cache matched fixed-shape eager bit for bit.

### CUDA Graphs in the scheduler

Same model, GPU, and PyTorch. Reused the offline vLLM workloads with a 2,080-token slot capacity. Medians of five runs after two warmups. Greedy outputs matched eager in every run.

| Workload | Output tok/s, eager → graph | p95 inter-token gap (ms), eager → graph | TTFT by request (ms), eager → graph |
| --- | ---: | ---: | ---: |
| 128 → 64 | 66.74 → 76.94 | 16.97 → 13.47 | 19.84 → 21.24 |
| 1,024 → 64 | 57.68 → 65.42 | 16.49 → 13.45 | 171.00 → 171.60 |
| 128 → 64 + 2,048 → 32 | 71.47 → 74.00 | 40.14 → 39.07 | 20.66 / 590.93 → 20.01 / 577.65 |

Scheduler initialization with the model already loaded took 15 ms eager and 531 ms with graph warmup and capture in one startup measurement.

### Single-request bottleneck checks

Same setup. Medians of five warmed paired runs. Greedy outputs matched within each comparison.

| Workload and change | Result |
| --- | ---: |
| 1,024-token prefill, 128-token chunks → whole prompt | TTFT 171.55 → 168.91 ms |
| 1,024-token whole-prompt prefill, dense attention → PyTorch FlashAttention | First-token step 166.04 → 109.59 ms |
| 128-token prompt, graph KV width 2,080 → 192 | p95 inter-token gap 13.10 → 12.71 ms |

### Fused SDPA prefill

Same setup. Medians of five warmed paired runs. Production dispatch selected FlashAttention in all 16 layers for both whole-prompt and cached-chunk prefill. Greedy tokens matched dense attention.

| Workload | New request TTFT (ms), dense → fused | Longest active-stream gap (ms) | Output tok/s |
| --- | ---: | ---: | ---: |
| 1,024 tokens, whole prompt | 166.44 → 109.47 | | |
| 1,024 tokens, 128-token chunks | 166.75 → 151.11 | | |
| Staggered 2,048-token prompt, 128-token chunks | 574.93 → 510.48 | 49.31 → 40.07 | 74.37 → 78.25 |
