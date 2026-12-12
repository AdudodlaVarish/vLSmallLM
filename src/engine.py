import torch
from torch import Tensor

from .models.kv_cache import KVCache, KVCacheSlots
from .models.llama import Llama


@torch.inference_mode()
def step(model: Llama, input_ids: Tensor, cache: KVCache | KVCacheSlots) -> Tensor:
    """Append a prompt or decode token to the cache and select one token per row."""
    if cache is None:
        raise ValueError("step requires a caller-owned KV cache")

    logits = model(input_ids, cache=cache, use_cache=True, last_token_only=True).logits
    assert logits is not None
    return logits[:, -1, :].argmax(dim=-1)


def prefill_chunk(model: Llama, input_ids: Tensor, cache: KVCache) -> None:
    """Append an intermediate prompt chunk to the cache."""
    model(input_ids, cache=cache, use_cache=True, return_logits=False)
