import torch
from torch import Tensor

from .models.kv_cache import KVCache, KVCacheSlots
from .models.llama import Llama


@torch.inference_mode()
def step(model: Llama, input_ids: Tensor, cache: KVCache | KVCacheSlots) -> Tensor:
    """Append a prompt or decode token to the cache and select one token per row."""
    if cache is None:
        raise ValueError("step requires a caller-owned KV cache")

    output = model(input_ids, cache=cache, use_cache=True, last_token_only=True)
    return output.logits[:, -1, :].argmax(dim=-1)
