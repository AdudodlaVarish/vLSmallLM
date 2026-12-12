from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import count

import torch
from torch import Tensor

from .engine import step
from .models.kv_cache import KVCache
from .models.llama import Llama


@dataclass(frozen=True)
class TokenEvent:
    request_id: int
    token_id: int
    finished: bool


@dataclass
class _Request:
    request_id: int
    prompt_ids: tuple[int, ...]
    remaining_tokens: int
    next_input_ids: Tensor | None = None


class Scheduler:
    """Run queued requests in FIFO order on a single serving loop."""

    def __init__(self, model: Llama, *, eos_token_id: int | None = None):
        self._model = model
        self._eos_token_id = eos_token_id
        self._requests: deque[_Request] = deque()
        self._request_ids = count()
        self._cache: KVCache | None = None

    def submit(self, prompt_ids: Sequence[int], max_new_tokens: int) -> int:
        """Queue a tokenized prompt and return its request ID."""
        prompt = tuple(prompt_ids)
        if not prompt:
            raise ValueError("prompt_ids must contain at least one token")
        if not isinstance(max_new_tokens, int) or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        if len(prompt) + max_new_tokens - 1 > self._model.max_context_length:
            raise ValueError("prompt and generation budget exceed the model context length")
        vocab_size = self._model.embedding_weight.size(0)
        if any(
            not isinstance(token_id, int) or not 0 <= token_id < vocab_size
            for token_id in prompt
        ):
            raise ValueError("prompt_ids must contain integer token IDs in the model vocabulary")

        request_id = next(self._request_ids)
        self._requests.append(_Request(request_id, prompt, max_new_tokens))
        return request_id

    def tick(self) -> TokenEvent | None:
        """Run one prefill or decode step and return its token, or None when idle."""
        if not self._requests:
            return None

        request = self._requests[0]
        cache = self._cache
        input_ids = request.next_input_ids
        if input_ids is None:
            # The final generated token is returned without feeding it back in.
            capacity = len(request.prompt_ids) + request.remaining_tokens - 1
            cache = self._model.reserve_cache(1, capacity, cache)
            self._cache = cache
            input_ids = torch.tensor(
                [request.prompt_ids], dtype=torch.long, device=self._model.device
            )

        assert cache is not None
        past_length = cache.length
        try:
            next_ids = step(self._model, input_ids, cache)
            token_id = int(next_ids.item())
        except Exception:
            # A failure after the forward pass leaves the next position available for retry.
            cache.length = past_length
            raise

        request.remaining_tokens -= 1
        finished = request.remaining_tokens == 0 or token_id == self._eos_token_id
        if finished:
            cache.reset()
            self._requests.popleft()
        else:
            request.next_input_ids = next_ids[:, None]
        return TokenEvent(request.request_id, token_id, finished)
