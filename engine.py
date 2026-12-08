from collections.abc import Callable, Sequence
from transformers import PreTrainedModel
from torch import Tensor 

import torch


def decode_step(
        token_ids: Sequence[int],
        next_logits: Callable[[Sequence[int]], Tensor]
) -> int: 

    scores = next_logits(token_ids)
    return scores.argmax(dim=0).item()

def next_logits(
        model: PreTrainedModel,
        token_ids: Sequence[int]
):

    input_ids = torch.Tensor(token_ids, dtype=torch.long, device=model.device).unsqueeze(0)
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
        lambda ids: next_logits[model, ids]
    )
   