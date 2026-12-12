from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import count

import torch
from torch import Tensor

from .cuda_graph import CUDADecodeGraph
from .engine import prefill_chunk, step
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
    """Admit requests in FIFO order and decode up to two together."""

    def __init__(
        self,
        model: Llama,
        *,
        capacity: int,
        eos_token_id: int | None = None,
        prefill_chunk_size: int = 128,
        use_cuda_graphs: bool = True,
    ):
        if not isinstance(prefill_chunk_size, int) or prefill_chunk_size < 1:
            raise ValueError("prefill_chunk_size must be a positive integer")
        self._model = model
        self._eos_token_id = eos_token_id
        self._prefill_chunk_size = prefill_chunk_size
        self._waiting: deque[_Request] = deque()
        self._active: list[_Request | None] = [None, None]
        self._request_ids = count()
        self._cache = model.allocate_cache_slots(batch_size=len(self._active), capacity=capacity)
        self._decode_graphs = (
            tuple(CUDADecodeGraph(model, self._cache, slot) for slot in range(len(self._active)))
            if use_cuda_graphs and model.device.type == "cuda"
            else ()
        )
        self._decode_next = False

    def submit(self, prompt_ids: Sequence[int], max_new_tokens: int) -> int:
        """Queue a tokenized prompt and return its request ID."""
        prompt = tuple(prompt_ids)
        if not prompt:
            raise ValueError("prompt_ids must contain at least one token")
        if not isinstance(max_new_tokens, int) or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        # The last output token never needs a cache position of its own.
        if len(prompt) + max_new_tokens - 1 > self._cache.slot(0).capacity:
            raise ValueError("prompt and generation budget exceed the cache slot capacity")
        vocab_size = self._model.embedding_weight.size(0)
        if any(
            not isinstance(token_id, int) or not 0 <= token_id < vocab_size
            for token_id in prompt
        ):
            raise ValueError("prompt_ids must contain integer token IDs in the model vocabulary")

        request_id = next(self._request_ids)
        self._waiting.append(_Request(request_id, prompt, max_new_tokens))
        return request_id

    @torch.inference_mode()
    def tick(self) -> list[TokenEvent] | None:
        """Run one forward pass. Return [] during intermediate prefill or None when idle."""
        active = [(slot, request) for slot, request in enumerate(self._active) if request is not None]
        ready = [(slot, request) for slot, request in active if request.next_input_ids is not None]
        if not self._decode_next:
            for slot, request in active:
                if request.next_input_ids is None:
                    return self._prefill(slot, request, decode_ready=bool(ready))

            if self._waiting and len(active) < len(self._active):
                slot = self._active.index(None)
                events = self._prefill(slot, self._waiting[0], decode_ready=bool(ready))
                self._waiting.popleft()
                return events

        if not ready:
            return None

        inputs = []
        for _, request in ready:
            assert request.next_input_ids is not None
            inputs.append(request.next_input_ids)
        input_ids = inputs[0] if len(inputs) == 1 else torch.cat(inputs, dim=0)
        events = self._step(ready, input_ids)
        self._decode_next = False
        return events

    def _prefill(self, slot: int, request: _Request, *, decode_ready: bool) -> list[TokenEvent]:
        cache = self._cache.slot(slot)
        start = cache.length
        end = min(start + self._prefill_chunk_size, len(request.prompt_ids))
        input_ids = torch.tensor(
            [request.prompt_ids[start:end]], dtype=torch.long, device=self._model.device
        )
        if end == len(request.prompt_ids):
            events = self._step([(slot, request)], input_ids)
        else:
            try:
                prefill_chunk(self._model, input_ids, cache)
            except Exception:
                cache.length = start
                raise
            self._active[slot] = request
            events = []

        # Let ready requests decode between prompt chunks.
        self._decode_next = decode_ready
        return events

    def _step(self, scheduled: list[tuple[int, _Request]], input_ids: Tensor) -> list[TokenEvent]:
        slots = [self._cache.slot(slot) for slot, _ in scheduled]
        cache = slots[0] if len(slots) == 1 else self._cache
        past_lengths = [slot.length for slot in slots]
        first_index, first_request = scheduled[0]
        try:
            if self._decode_graphs and len(slots) == 1 and first_request.next_input_ids is not None:
                next_ids = self._decode_graphs[first_index].replay(input_ids)
            else:
                next_ids = step(self._model, input_ids, cache)
            token_ids = next_ids.tolist()
        except Exception:
            for slot, length in zip(slots, past_lengths):
                slot.length = length
            raise

        events = []
        for row, ((slot, request), token_id) in enumerate(zip(scheduled, token_ids)):
            request.remaining_tokens -= 1
            finished = request.remaining_tokens == 0 or token_id == self._eos_token_id
            if finished:
                self._cache.reset_slot(slot)
                self._active[slot] = None
            else:
                request.next_input_ids = next_ids[row:row + 1, None]
                self._active[slot] = request
            events.append(TokenEvent(request.request_id, token_id, finished))
        return events
