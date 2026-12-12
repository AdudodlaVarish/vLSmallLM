"""Compare offline token delivery with the same workloads in each engine's environment."""

import argparse
import json
import math
import random
from itertools import count
from pathlib import Path
from statistics import median
from time import perf_counter

import torch


WORKLOADS = {
    "single_128": ((128, 64),),
    "single_1024": ((1024, 64),),
    "staggered_128_2048": ((128, 64), (2048, 32)),
}
SECOND_ARRIVAL_TOKEN = 3
CUSTOM_CHUNK_SIZE = 128


def make_custom(checkpoint: Path, capacity: int, *, use_cuda_graphs: bool):
    from src.models.llama import Llama
    from src.scheduler import Scheduler

    model = Llama(checkpoint / "model.safetensors", device="cuda", dtype=torch.float16)
    scheduler = Scheduler(
        model, capacity=capacity, prefill_chunk_size=CUSTOM_CHUNK_SIZE,
        use_cuda_graphs=use_cuda_graphs,
    )

    def tick():
        return [
            (event.request_id, (event.token_id,), event.finished)
            for event in scheduler.tick() or []
        ]

    return scheduler.submit, tick, {
        "prefill_chunk_size": CUSTOM_CHUNK_SIZE, "cuda_graphs": use_cuda_graphs,
    }


def make_vllm(checkpoint: Path, capacity: int, token_budget: int | None):
    from vllm import EngineArgs, LLMEngine, SamplingParams, __version__
    from vllm.sampling_params import RequestOutputKind

    engine = LLMEngine.from_engine_args(
        EngineArgs(
            model=str(checkpoint),
            dtype="half",
            max_model_len=capacity,
            max_num_seqs=2,
            gpu_memory_utilization=0.65,
            enable_prefix_caching=False,
            disable_log_stats=True,
            max_num_batched_tokens=token_budget,
        )
    )
    request_ids = count()

    def submit(prompt_ids, max_tokens):
        request_id = str(next(request_ids))
        params = SamplingParams(
            temperature=0.0,
            max_tokens=max_tokens,
            ignore_eos=True,
            detokenize=False,
            output_kind=RequestOutputKind.DELTA,
        )
        engine.add_request(request_id, {"prompt_token_ids": prompt_ids}, params)
        return request_id

    def tick():
        return [
            (output.request_id, completion.token_ids, output.finished)
            for output in engine.step()
            for completion in output.outputs
        ]

    config = engine.vllm_config
    return submit, tick, {
        "version": __version__,
        "max_num_batched_tokens": config.scheduler_config.max_num_batched_tokens,
        "cudagraph_mode": str(config.compilation_config.cudagraph_mode),
    }


def measure(submit, tick, requests):
    request_ids, arrivals, tokens, timestamps = [], {}, {}, {}
    unfinished = set()

    def admit(index):
        arrivals[index] = perf_counter()
        request_id = submit(*requests[index])
        request_ids.append(request_id)
        unfinished.add(request_id)
        tokens[request_id], timestamps[request_id] = [], []

    admit(0)
    while unfinished:
        outputs = tick()
        now = perf_counter()
        for request_id, new_tokens, finished in outputs:
            tokens[request_id].extend(new_tokens)
            timestamps[request_id].extend([now] * len(new_tokens))
            if finished:
                unfinished.remove(request_id)

        if len(request_ids) < len(requests) and len(tokens[request_ids[0]]) >= SECOND_ARRIVAL_TOKEN:
            admit(1)

    end = perf_counter()
    output_ids = [tokens[request_id] for request_id in request_ids]
    if [len(ids) for ids in output_ids] != [budget for _, budget in requests]:
        raise RuntimeError("The engine did not produce the requested number of tokens")

    gaps = sorted(
        (later - earlier) * 1000
        for times in timestamps.values()
        for earlier, later in zip(times, times[1:])
    )
    first_times = timestamps[request_ids[0]]
    return {
        "output_tps": sum(map(len, output_ids)) / (end - arrivals[0]),
        "ttft_ms": [
            (timestamps[request_id][0] - arrivals[index]) * 1000
            for index, request_id in enumerate(request_ids)
        ],
        "p95_gap_ms": gaps[math.ceil(0.95 * len(gaps)) - 1],
        "longest_first_gap_ms": max(b - a for a, b in zip(first_times, first_times[1:])) * 1000,
        "token_ids": output_ids,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("custom", "vllm"))
    parser.add_argument("checkpoint", type=Path, help="Local Llama 3.2 1B checkpoint directory")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--custom-eager", action="store_true", help="Disable CUDA Graphs on the custom backend")
    parser.add_argument("--vllm-token-budget", type=int, help="Override vLLM's tokens per scheduler step")
    parser.add_argument("--output", type=Path, required=True, help="Write JSON timings and token IDs here")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    if args.custom_eager and args.backend != "custom":
        parser.error("--custom-eager requires the custom backend")
    if args.vllm_token_budget is not None and (args.backend != "vllm" or args.vllm_token_budget < 1):
        parser.error("--vllm-token-budget requires the vllm backend and a positive token budget")

    capacity = max(length + budget for workload in WORKLOADS.values() for length, budget in workload)
    checkpoint = args.checkpoint.resolve()
    if args.backend == "custom":
        submit, tick, metadata = make_custom(checkpoint, capacity, use_cuda_graphs=not args.custom_eager)
    else:
        submit, tick, metadata = make_vllm(checkpoint, capacity, args.vllm_token_budget)
    metadata.update(backend=args.backend, torch=torch.__version__, gpu=torch.cuda.get_device_name())

    rng = random.Random(0)
    report = {"metadata": metadata, "workloads": {}}
    for name, workload in WORKLOADS.items():
        requests = [
            ([rng.randrange(1000) for _ in range(length)], budget) for length, budget in workload
        ]
        for _ in range(2):
            measure(submit, tick, requests)
        runs = [measure(submit, tick, requests) for _ in range(args.runs)]
        report["workloads"][name] = runs
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"{name}: {median(run['output_tps'] for run in runs):.2f} output tok/s", flush=True)


if __name__ == "__main__":
    main()
