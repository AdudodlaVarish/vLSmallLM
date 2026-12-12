import torch
from torch import Tensor

from .engine import step
from .models.kv_cache import FixedDecodeSlot, KVCacheSlots
from .models.llama import Llama


class CUDADecodeGraph:
    """Capture one decode step against the scheduler's existing KV slot."""

    @torch.inference_mode()
    def __init__(self, model: Llama, slots: KVCacheSlots, index: int):
        self._cache = FixedDecodeSlot(slots, index)
        self._slot = self._cache.slot(0)
        self._input_ids = torch.zeros((1, 1), dtype=torch.long, device=model.device)

        with torch.cuda.device(model.device):
            current = torch.cuda.current_stream()
            warmup_stream = torch.cuda.Stream()
            warmup_stream.wait_stream(current)
            with torch.cuda.stream(warmup_stream):
                for _ in range(3):
                    step(model, self._input_ids, self._cache)
            current.wait_stream(warmup_stream)

            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph):
                self._output_ids = step(model, self._input_ids, self._cache)

            slots.reset_slot(index)

    @torch.inference_mode()
    def replay(self, input_ids: Tensor) -> Tensor:
        self._slot.reserve(self._slot.length + 1)
        self._input_ids.copy_(input_ids)
        self._cache.position.fill_(self._slot.length)
        self._graph.replay()

        self._slot.length += 1
        # A request can keep this token while another forward runs or retries.
        return self._output_ids.clone()
