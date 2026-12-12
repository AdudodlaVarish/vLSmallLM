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
