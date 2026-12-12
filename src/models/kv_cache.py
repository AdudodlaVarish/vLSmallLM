import torch
from torch import Tensor


class KVCache:
    """Contiguous KV storage for an unpadded batch with a shared sequence length.

    Storage dimensions are [layer, key_or_value, batch, kv_head, token, head_dim].
    Each batch owns its cache and updates it in place.
    """

    def __init__(self, storage: Tensor, *, max_capacity: int, growable: bool):
        self._storage = storage
        self._max_capacity = max_capacity
        self._growable = growable
        self.length = 0

    @property
    def capacity(self) -> int:
        return self._storage.size(-2)

    def matches(self, shape: tuple[int, ...], like: Tensor) -> bool:
        return (
            self._storage.shape == shape
            and self._storage.device == like.device
            and self._storage.dtype == like.dtype
        )

    def reserve(self, required: int) -> None:
        if required <= self.capacity:
            return
        if not self._growable or required > self._max_capacity:
            limit = self._max_capacity if self._growable else self.capacity
            raise ValueError(f"KV cache needs {required} token slots, but its limit is {limit}")

        capacity = min(self._max_capacity, max(required, 2 * self.capacity))
        shape = (*self._storage.shape[:-2], capacity, self._storage.size(-1))
        storage = self._storage.new_empty(shape)
        storage[..., :self.length, :].copy_(self._storage[..., :self.length, :])
        self._storage = storage

    def write(self, layer: int, key: Tensor, value: Tensor) -> tuple[Tensor, Tensor]:
        end = self.length + key.size(-2)
        keys, values = self._storage[layer].unbind(dim=0)
        keys[..., self.length:end, :].copy_(key)
        values[..., self.length:end, :].copy_(value)
        return keys[..., :end, :], values[..., :end, :]

    def __getitem__(self, layer: int) -> tuple[Tensor, Tensor]:
        keys, values = self._storage[layer, ..., :self.length, :].unbind(dim=0)
        return keys, values

    def reset(self) -> None:
        self.length = 0


class KVCacheSlots:
    """Fixed cache slots with independent lengths and shared batched storage."""

    def __init__(self, storage: Tensor):
        self._storage = storage
        self._slots = tuple(
            KVCache(
                storage.narrow(2, index, 1),
                max_capacity=storage.size(-2),
                growable=False,
            )
            for index in range(storage.size(2))
        )

    def slot(self, index: int) -> KVCache:
        """Return a single-row cache for prefilling this slot."""
        return self._slots[index]

    def reset_slot(self, index: int) -> None:
        """Clear stale values so a shorter request can safely reuse the slot."""
        self._storage[:, :, index].zero_()
        self._slots[index].reset()

    @property
    def lengths(self) -> tuple[int, ...]:
        return tuple(slot.length for slot in self._slots)

    def write(
        self, layer: int, key: Tensor, value: Tensor, positions: Tensor, key_length: int
    ) -> tuple[Tensor, Tensor]:
        keys, values = self._storage[layer].unbind(dim=0)
        indices = positions[:, None, :, None].expand_as(key)
        keys.scatter_(-2, indices, key)
        values.scatter_(-2, indices, value)
        return keys[..., :key_length, :], values[..., :key_length, :]

    def advance(self) -> None:
        for slot in self._slots:
            slot.length += 1


class FixedDecodeSlot(KVCacheSlots):
    """One slot with graph-stable storage and a GPU position input."""

    def __init__(self, slots: KVCacheSlots, index: int):
        self._storage = slots._storage.narrow(2, index, 1)
        self._slots = (slots.slot(index),)
        self.position = torch.zeros((1, 1), dtype=torch.long, device=self._storage.device)
        self.key_indices = torch.arange(self._storage.size(-2), device=self._storage.device)

    def advance(self) -> None:
        """The graph runner updates the shared slot length after replay."""
