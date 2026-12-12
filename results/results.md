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
