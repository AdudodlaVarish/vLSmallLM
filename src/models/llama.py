import json
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import Tensor
from torch.nn.attention.bias import causal_lower_right

from .kv_cache import FixedDecodeSlot, KVCache, KVCacheSlots


def embed_tokens(input_ids: Tensor, weight: Tensor) -> Tensor:
    return F.embedding(input_ids, weight)


def rms_norm(
    hidden_states: Tensor,
    weight: Tensor,
    eps: float = 1e-5,
) -> Tensor:
    input_dtype = hidden_states.dtype

    x = hidden_states.float()
    mean_square = x.square().mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(mean_square + eps)

    return x.to(input_dtype) * weight


def qkv_projection(
    hidden_states: Tensor,
    q_weight: Tensor,
    k_weight: Tensor,
    v_weight: Tensor,
    num_heads: int = 32,
    num_kv_heads: int = 8,
) -> tuple[Tensor, Tensor, Tensor]:

    batch_size, seq_len, _ = hidden_states.shape
    head_dim = q_weight.size(0) // num_heads

    q = F.linear(hidden_states, q_weight)
    k = F.linear(hidden_states, k_weight)
    v = F.linear(hidden_states, v_weight)

    q = q.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
    k = k.view(batch_size, seq_len, num_kv_heads, head_dim).transpose(1, 2)
    v = v.view(batch_size, seq_len, num_kv_heads, head_dim).transpose(1, 2)

    return q, k, v


def rope_inv_freq(
    head_dim: int = 64,
    theta: float = 500_000.0,
    factor: float = 32.0,
    low_freq_factor: float = 1.0,
    high_freq_factor: float = 4.0,
    original_context_length: int = 8192,
) -> Tensor:

    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2).float() / head_dim)
    )

    wavelength = 2 * torch.pi / inv_freq

    low_wavelength = original_context_length / low_freq_factor
    high_wavelength = original_context_length / high_freq_factor

    smooth = (
        original_context_length / wavelength - low_freq_factor
    ) / (high_freq_factor - low_freq_factor)

    scaled_freq = torch.where(
        wavelength > low_wavelength,
        inv_freq / factor,
        inv_freq,
    )

    medium_freq = (
        (1 - smooth) * inv_freq / factor
        + smooth * inv_freq
    )

    is_medium = (
        (wavelength >= high_wavelength)
        & (wavelength <= low_wavelength)
    )

    return torch.where(is_medium, medium_freq, scaled_freq)


def rope_cos_sin(
    position_ids: Tensor,
    inv_freq: Tensor,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:

    inv_freq = inv_freq.to(position_ids.device)

    freqs = position_ids.float().unsqueeze(-1) * inv_freq

    angles = torch.cat((freqs, freqs), dim=-1)

    cos = angles.cos().to(dtype)
    sin = angles.sin().to(dtype)

    return cos, sin


def rotate_half(x: Tensor) -> Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    q: Tensor,
    k: Tensor,
    cos: Tensor,
    sin: Tensor,
) -> tuple[Tensor, Tensor]:

    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)

    q_rotated = q * cos + rotate_half(q) * sin
    k_rotated = k * cos + rotate_half(k) * sin

    return q_rotated, k_rotated


def grouped_query_attention(
    q: Tensor, k: Tensor, v: Tensor, causal_mask: Tensor
) -> Tensor:
    batch_size, num_heads, query_length, head_dim = q.shape
    num_kv_heads, key_length = k.shape[1:3]

    # Stack the query rows that share each KV head to avoid copying K and V.
    grouped_q = q.reshape(batch_size, num_kv_heads, -1, head_dim)
    scores = (grouped_q @ k.transpose(-2, -1)) * (head_dim ** -0.5)
    scores = scores.view(batch_size, num_heads, query_length, key_length)
    scores.masked_fill_(causal_mask, float("-inf"))
    probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)

    context = probs.reshape(batch_size, num_kv_heads, -1, key_length) @ v
    context = context.reshape(batch_size, num_heads, query_length, head_dim)
    return context.transpose(1, 2).reshape(batch_size, query_length, -1)


def prefill_attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    query_length, key_length = q.size(-2), k.size(-2)
    full_prompt = query_length == key_length
    # Cached chunk queries align with the last query_length key positions.
    bias = None if full_prompt else causal_lower_right(query_length, key_length)
    context = F.scaled_dot_product_attention(
        q, k, v, attn_mask=bias, is_causal=full_prompt, enable_gqa=True
    )
    return context.transpose(1, 2).reshape(q.size(0), query_length, -1)


def swiglu(
    hidden_states: Tensor, gate_weight: Tensor, up_weight: Tensor, down_weight: Tensor
) -> Tensor:
    gate = F.silu(F.linear(hidden_states, gate_weight))
    up = F.linear(hidden_states, up_weight)
    return F.linear(gate * up, down_weight)


class LlamaOutput(NamedTuple):
    logits: Tensor | None
    cache: KVCache | KVCacheSlots | None


class Llama:

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
    ):
        checkpoint_path = Path(checkpoint_path)
        config = json.loads(checkpoint_path.with_name("config.json").read_text())
        rope = config.get("rope_parameters") or config["rope_scaling"]
        if rope["rope_type"] != "llama3":
            raise ValueError("Llama expects llama3 rotary position embeddings")

        self.num_layers = config["num_hidden_layers"]
        self.num_heads = config["num_attention_heads"]
        self.num_kv_heads = config["num_key_value_heads"]
        self.norm_eps = config["rms_norm_eps"]
        self.head_dim = config.get("head_dim") or config["hidden_size"] // self.num_heads
        self.max_context_length = config["max_position_embeddings"]

        with safe_open(checkpoint_path, framework="pt", device="cpu") as f:
            self.weights = {
                key: f.get_tensor(key).to(device=device, dtype=dtype)
                for key in f.keys()
            }

        self.embedding_weight = self.weights["model.embed_tokens.weight"]
        self.device = self.embedding_weight.device
        self.lm_head_weight = (
            self.embedding_weight
            if config["tie_word_embeddings"]
            else self.weights["lm_head.weight"]
        )
        self.inv_freq = rope_inv_freq(
            head_dim=self.head_dim,
            theta=rope.get("rope_theta", config.get("rope_theta", 500_000.0)),
            factor=rope["factor"],
            low_freq_factor=rope["low_freq_factor"],
            high_freq_factor=rope["high_freq_factor"],
            original_context_length=rope["original_max_position_embeddings"],
        ).to(self.device)

    def _cache_shape(self, batch_size: int, capacity: int) -> tuple[int, ...]:
        if batch_size < 1 or not 1 <= capacity <= self.max_context_length:
            raise ValueError(
                f"KV cache requires a positive batch size and capacity from 1 to "
                f"{self.max_context_length}"
            )
        return (self.num_layers, 2, batch_size, self.num_kv_heads, capacity, self.head_dim)

    def allocate_cache(
        self, batch_size: int, capacity: int, *, growable: bool = False
    ) -> KVCache:
        """Reserve token capacity per sequence on this model's device and dtype."""
        return KVCache(
            self.embedding_weight.new_empty(self._cache_shape(batch_size, capacity)),
            max_capacity=self.max_context_length,
            growable=growable,
        )

    def allocate_cache_slots(self, batch_size: int, capacity: int) -> KVCacheSlots:
        """Reserve fixed slots for separately prefilled sequences."""
        # Masked values still participate in the value matmul and must be initialized.
        return KVCacheSlots(self.embedding_weight.new_zeros(self._cache_shape(batch_size, capacity)))

    def reserve_cache(
        self, batch_size: int, tokens_to_append: int, cache: KVCache | None = None
    ) -> KVCache:
        """Reserve space for a whole generation or a single forward pass."""
        if cache is None:
            return self.allocate_cache(batch_size, tokens_to_append, growable=True)
        if not isinstance(cache, KVCache) or not cache.matches(
            self._cache_shape(batch_size, cache.capacity), self.embedding_weight
        ):
            raise ValueError("KV cache must match the model shape, batch size, device, and dtype")
        cache.reserve(cache.length + tokens_to_append)
        return cache

    @torch.inference_mode()
    def __call__(
        self,
        input_ids: Tensor,
        *,
        cache: KVCache | KVCacheSlots | None = None,
        use_cache: bool = False,
        last_token_only: bool = False,
        return_logits: bool = True,
    ) -> LlamaOutput:
        """Score a token batch, using one input token per slot for mixed-length decode."""
        if input_ids.ndim != 2 or input_ids.numel() == 0:
            raise ValueError("input_ids must be a non-empty [batch_size, sequence_length] tensor")
        batch_size, sequence_length = input_ids.shape
        if isinstance(cache, KVCacheSlots):
            positions, causal_mask = self._slotted_decode_positions(
                cache, batch_size, sequence_length
            )
        else:
            if use_cache or cache is not None:
                cache = self.reserve_cache(batch_size, sequence_length, cache)

            past_length = cache.length if cache is not None else 0
            total_length = past_length + sequence_length
            positions = torch.arange(past_length, total_length, device=self.device)[None, :]
            fused_prefill = (
                sequence_length > 1 and self.device.type == "cuda"
                and self.embedding_weight.dtype in (torch.float16, torch.bfloat16)
            )
            causal_mask = None
            if not fused_prefill:
                causal_mask = torch.arange(total_length, device=self.device) > positions[0, :, None]

        hidden_states = embed_tokens(input_ids.to(self.device), self.embedding_weight)
        cos, sin = rope_cos_sin(positions, self.inv_freq, hidden_states.dtype)
        for index in range(self.num_layers):
            hidden_states = self._decoder_layer(
                hidden_states, index, cos, sin, causal_mask, positions, cache
            )

        logits = None
        if return_logits:
            if last_token_only:
                hidden_states = hidden_states[:, -1:, :]
            hidden_states = rms_norm(hidden_states, self.weights["model.norm.weight"], self.norm_eps)
            logits = F.linear(hidden_states, self.lm_head_weight)
        if use_cache:
            if isinstance(cache, KVCacheSlots):
                cache.advance()
            elif cache is not None:
                cache.length += sequence_length
        return LlamaOutput(logits, cache if use_cache else None)

    def _slotted_decode_positions(
        self, cache: KVCacheSlots, batch_size: int, sequence_length: int
    ) -> tuple[Tensor, Tensor]:
        if isinstance(cache, FixedDecodeSlot):
            positions = cache.position
            return positions, cache.key_indices > positions[:, None, :, None]

        lengths = cache.lengths
        if sequence_length != 1 or len(lengths) != batch_size:
            raise ValueError("slotted decode requires one input token per cache slot")
        if not all(lengths):
            raise ValueError("prefill each cache slot before batched decode")

        first_slot = cache.slot(0)
        if not first_slot.matches(self._cache_shape(1, first_slot.capacity), self.embedding_weight):
            raise ValueError("KV cache slots must match the model shape, device, and dtype")
        key_length = max(lengths) + 1
        first_slot.reserve(key_length)

        positions = torch.tensor(lengths).to(self.device, non_blocking=True)[:, None]
        causal_mask = torch.arange(key_length, device=self.device) > positions[:, None, :, None]
        return positions, causal_mask

    def _decoder_layer(
        self,
        hidden_states: Tensor,
        index: int,
        cos: Tensor,
        sin: Tensor,
        causal_mask: Tensor | None,
        positions: Tensor,
        cache: KVCache | KVCacheSlots | None,
    ) -> Tensor:
        weights = self.weights
        layer = f"model.layers.{index}"
        attn = f"{layer}.self_attn"
        normed = rms_norm(
            hidden_states, weights[f"{layer}.input_layernorm.weight"], self.norm_eps
        )
        q, k, v = qkv_projection(
            normed,
            weights[f"{attn}.q_proj.weight"],
            weights[f"{attn}.k_proj.weight"],
            weights[f"{attn}.v_proj.weight"],
            self.num_heads,
            self.num_kv_heads,
        )
        q, k = apply_rope(q, k, cos, sin)
        if isinstance(cache, KVCacheSlots):
            assert causal_mask is not None
            k, v = cache.write(index, k, v, positions, causal_mask.size(-1))
        elif cache is not None:
            k, v = cache.write(index, k, v)

        if causal_mask is None:
            context = prefill_attention(q, k, v)
        else:
            context = grouped_query_attention(q, k, v, causal_mask)
        hidden_states = hidden_states + F.linear(context, weights[f"{attn}.o_proj.weight"])

        normed = rms_norm(
            hidden_states, weights[f"{layer}.post_attention_layernorm.weight"], self.norm_eps
        )
        return hidden_states + swiglu(
            normed,
            weights[f"{layer}.mlp.gate_proj.weight"],
            weights[f"{layer}.mlp.up_proj.weight"],
            weights[f"{layer}.mlp.down_proj.weight"],
        )
