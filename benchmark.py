import argparse
from statistics import median
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from engine import generate


def timed_generate(model, prompt_ids, max_new_tokens):
    device = model.device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    generated_ids = generate(model, prompt_ids, max_new_tokens)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return len(generated_ids), perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    if args.max_new_tokens < 1 or args.runs < 1 or args.warmup < 0:
        parser.error("Use positive values for --max-new-tokens and --runs, and a nonnegative --warmup")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompt_ids = tokenizer.encode(args.prompt)
    if not prompt_ids:
        parser.error("The prompt must encode to at least one token")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()

    for _ in range(args.warmup):
        generate(model, prompt_ids, args.max_new_tokens)

    latencies = []
    total_tokens = 0
    for _ in range(args.runs):
        token_count, elapsed = timed_generate(model, prompt_ids, args.max_new_tokens)
        total_tokens += token_count
        latencies.append(elapsed)

    first_token_latencies = [
        timed_generate(model, prompt_ids, 1)[1] for _ in range(args.runs)
    ]
    print(f"{args.model} on {device} ({dtype})")
    print(f"{len(prompt_ids)} prompt tokens, {total_tokens} output tokens across {args.runs} runs")
    print(f"Median generation latency: {median(latencies) * 1000:.1f} ms")
    print(f"Median first-token latency (separate run): {median(first_token_latencies) * 1000:.1f} ms")
    print(f"Throughput (including first token): {total_tokens / sum(latencies):.1f} tokens/s")


if __name__ == "__main__":
    main()
