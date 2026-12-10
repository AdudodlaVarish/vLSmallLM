from pathlib import Path
import torch
from models.llama import (
    load_weight,
    load_token_embeddings,
    embed_tokens,
    rms_norm,
)
from safetensors import safe_open


checkpoint_path = Path.home() / (
    ".cache/huggingface/hub/"
    "models--meta-llama--Llama-3.2-1B/"
    "snapshots/4e20de362430cd3b72f300e6b0f18e50e7166e08/"
    "model.safetensors"
)

embedding_weight = load_token_embeddings(str(checkpoint_path))

norm_weight = load_weight(
    str(checkpoint_path),
    "model.layers.0.input_layernorm.weight",
)

input_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)

hidden_states = embed_tokens(input_ids, embedding_weight)
normalized_states = rms_norm(hidden_states, norm_weight)

print("Embedding weight:", embedding_weight.shape)
print("Norm weight:", norm_weight.shape)
print("Hidden states:", hidden_states.shape)
print("Normalized states:", normalized_states.shape)
print("Output dtype:", normalized_states.dtype)


from transformers.models.llama.modeling_llama import LlamaRMSNorm

reference = LlamaRMSNorm(
    hidden_size=2048,
    eps=1e-5,
).to(dtype=norm_weight.dtype)

with torch.no_grad():
    reference.weight.copy_(norm_weight)
    expected = reference(hidden_states)

torch.testing.assert_close(normalized_states, expected)

print("RMSNorm correctness test passed!")