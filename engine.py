from collections.abc import Sequence
from transformers import Cache, PreTrainedModel
from torch import Tensor 

import torch


@torch.inference_mode()
def greedy_decode_step(model: PreTrainedModel, 
                       token_ids: Sequence[int]) -> int:
    """Single Sequence Decode, no kv"""

    input_ids = torch.tensor(token_ids, dtype=torch.long, device=model.device).unsqueeze(0)
    output = model(input_ids=input_ids, use_cache=False)
    return output.logits[0, -1, :].argmax().item()


def generate(
        model: PreTrainedModel,
        prompt_ids: Sequence[int],
        max_new_tokens: int,
):
    """Single Sequence Generate, no kv"""

    running_prompt_ids = list(prompt_ids)
    starting_length = len(prompt_ids)

    for _ in range(max_new_tokens):
        new_token = greedy_decode_step(model, running_prompt_ids)
        running_prompt_ids.append(new_token)

    return running_prompt_ids[starting_length:]

@torch.inference_mode()
def batched_cached_decode_step(
    model: PreTrainedModel,
    input_ids: Tensor,
    cache: Cache | None = None,
) -> tuple[Tensor, Cache]:
    """Batched decode step with kv"""

    if input_ids.ndim != 2 or input_ids.numel() == 0:
        raise ValueError("input_ids must be a non-empty [batch_size, sequence_length] tensor")

    output = model(input_ids=input_ids.to(model.device), cache=cache, use_cache=True)
    next_ids = output.logits[:, -1, :].argmax(dim=-1)
    return next_ids, output.cache

def batched_generate(
        model: PreTrainedModel,
        prompt_batch: Tensor,
        max_new_tokens: int,
        cache: Cache | None = None
) -> tuple[Tensor, Cache | None]:
    """Batched generation with kv"""

    if max_new_tokens <= 0:
        return torch.empty((prompt_batch.size(0), 0), dtype=torch.long, device=model.device), cache

    step_ids = prompt_batch
    steps = []

    for _ in range(max_new_tokens):
        next_ids, cache = batched_cached_decode_step(model, step_ids, cache)
        steps.append(next_ids)
        step_ids = next_ids.unsqueeze(-1)

    return torch.stack(steps, dim=1), cache

def cached_generate(
    model: PreTrainedModel,
    prompt_ids: Sequence[int],
    max_new_tokens: int,
    cache: Cache | None = None,
) -> tuple[list[int], Cache | None]:
    """Single Sequence generation with kv"""

    input_ids = torch.tensor(
        prompt_ids, dtype=torch.long, device=model.device
    ).unsqueeze(0)

    generated_ids, cache = batched_generate(
        model, input_ids, max_new_tokens, cache
    )

    return generated_ids[0].tolist(), cache
