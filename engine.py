from collections.abc import Sequence

import torch
from torch import Tensor
from transformers import Cache, PreTrainedModel

from models.kv_cache import KVCache
from models.llama import Llama


type Model = Llama | PreTrainedModel
type GenerationCache = KVCache | Cache


@torch.inference_mode()
def greedy_decode_step(model: Model, token_ids: Sequence[int]) -> int:
    """Select the next token for a single sequence without a cache."""

    input_ids = torch.tensor(token_ids, dtype=torch.long, device=model.device).unsqueeze(0)
    output = model(input_ids=input_ids, use_cache=False)
    return output.logits[0, -1, :].argmax().item()


def generate(
    model: Model,
    prompt_ids: Sequence[int],
    max_new_tokens: int,
) -> list[int]:
    """Generate from a single sequence, recomputing its prefix each step."""

    running_prompt_ids = list(prompt_ids)
    starting_length = len(prompt_ids)

    for _ in range(max_new_tokens):
        new_token = greedy_decode_step(model, running_prompt_ids)
        running_prompt_ids.append(new_token)

    return running_prompt_ids[starting_length:]


@torch.inference_mode()
def batched_cached_decode_step(
    model: Model,
    input_ids: Tensor,
    cache: GenerationCache | None = None,
) -> tuple[Tensor, GenerationCache]:
    """Process an unpadded token batch and return one next token per row."""

    if input_ids.ndim != 2 or input_ids.numel() == 0:
        raise ValueError("input_ids must be a non-empty [batch_size, sequence_length] tensor")

    output = model(input_ids=input_ids.to(model.device), cache=cache, use_cache=True)
    next_ids = output.logits[:, -1, :].argmax(dim=-1)
    return next_ids, output.cache


def batched_generate(
    model: Model,
    prompt_batch: Tensor,
    max_new_tokens: int,
    cache: GenerationCache | None = None,
) -> tuple[Tensor, GenerationCache | None]:
    """Generate with a cache holding the prefix through the last processed token."""

    if max_new_tokens <= 0:
        return torch.empty((prompt_batch.size(0), 0), dtype=torch.long, device=model.device), cache

    if isinstance(model, Llama):
        if prompt_batch.ndim != 2 or prompt_batch.numel() == 0:
            raise ValueError("prompt_batch must be a non-empty [batch_size, sequence_length] tensor")
        batch_size, prompt_length = prompt_batch.shape
        # The last generated token is returned before it is fed back into the model.
        cache = model.reserve_cache(batch_size, prompt_length + max_new_tokens - 1, cache)

    step_ids = prompt_batch
    steps = []

    for _ in range(max_new_tokens):
        next_ids, cache = batched_cached_decode_step(model, step_ids, cache)
        steps.append(next_ids)
        step_ids = next_ids.unsqueeze(-1)

    return torch.stack(steps, dim=1), cache


def cached_generate(
    model: Model,
    prompt_ids: Sequence[int],
    max_new_tokens: int,
    cache: GenerationCache | None = None,
) -> tuple[list[int], GenerationCache | None]:
    """Generate with a cache for a single sequence."""

    input_ids = torch.tensor(
        prompt_ids, dtype=torch.long, device=model.device
    ).unsqueeze(0)

    generated_ids, cache = batched_generate(
        model, input_ids, max_new_tokens, cache
    )

    return generated_ids[0].tolist(), cache
