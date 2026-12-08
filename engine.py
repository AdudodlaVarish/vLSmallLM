from collections.abc import Callable, Sequence

from torch import Tensor


def decode_step(
    token_ids: Sequence[int],
    next_logits: Callable[[Sequence[int]], Tensor],
) -> int:
    
    scores = next_logits(token_ids)
    return scores.argmax(dim=0).item()

def decode_step(
        token_ids: Sequence[int],
        next_logits: Callable[[Sequence[int]], Tensor]
) -> int: 

    scores = next_logits(token_ids)
    return scores.argmax(dim=0).item()
