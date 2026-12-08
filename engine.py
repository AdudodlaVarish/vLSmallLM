from collections.abc import Callable, Sequence
from transformers import Cache, PreTrainedModel
from torch import Tensor 

import torch


def decode_step(
        token_ids: Sequence[int],
        next_logits: Callable[[Sequence[int]], Tensor]
) -> int: 

    scores = next_logits(token_ids)
    return scores.argmax().item()

def next_logits(
        model: PreTrainedModel,
        token_ids: Sequence[int]
):

    input_ids = torch.tensor(token_ids, dtype=torch.long, device=model.device).unsqueeze(0)
    with torch.inference_mode():
        # (B, T, vocab_size)
        output = model(input_ids=input_ids, use_cache=False)

    return output.logits[0, -1, :]

def greedy_decode_step(
        model: PreTrainedModel,
        token_ids: Sequence[int]
) -> int:

    return decode_step(
        token_ids,
        lambda ids: next_logits(model, ids)
    )

def generate(
        model: PreTrainedModel,
        prompt_ids: Sequence[int],
        max_new_tokens: int,
):

    running_prompt_ids = list(prompt_ids)
    starting_length = len(prompt_ids)
    for _ in range(max_new_tokens):
        new_token = greedy_decode_step(model, running_prompt_ids)
        running_prompt_ids.append(new_token)

    return running_prompt_ids[starting_length:]

def cached_decode_step(
        model: PreTrainedModel,
        token_ids : Sequence[int],
        cache = None
):

    input_ids = torch.tensor(token_ids, dtype=torch.long, device=model.device).unsqueeze(0)

    with torch.inference_mode():
        output = model(input_ids, cache=cache, use_cache=True)

    cache = output.cache

    scores = output.logits[0, -1]
    return scores.argmax().item(), cache


@torch.inference_mode()
def batched_cached_decode_step(
    model: PreTrainedModel,
    input_ids: Tensor,
    cache: Cache | None = None,
) -> tuple[Tensor, Cache]:
    """Return one next-token ID per row of an unpadded batch."""
    if input_ids.ndim != 2 or input_ids.numel() == 0:
        raise ValueError("input_ids must be a non-empty [batch_size, sequence_length] tensor")

    input_ids = input_ids.to(model.device)
    output = model(input_ids=input_ids, cache=cache, use_cache=True)
    next_ids = output.logits[:, -1, :].argmax(dim=-1)
    return next_ids, output.cache


def cached_generate(
        model: PreTrainedModel,
        prompt_ids: Sequence[int],
        max_new_tokens: int,
        cache = None
):

    step_ids = prompt_ids 
    generated_ids = []
    for _ in range(max_new_tokens):
        next_id, cache = cached_decode_step(model, step_ids, cache=cache)
        generated_ids.append(next_id)
        step_ids = [next_id]

    return generated_ids, cache
