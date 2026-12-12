from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from src.engine import step
from src.models.llama import Llama


def main() -> None:
    model_id = "meta-llama/Llama-3.2-1B"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    checkpoint_dir = Path(
        snapshot_download(model_id, allow_patterns=["*.json", "model.safetensors"])
    )
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
    model = Llama(checkpoint_dir / "model.safetensors", device=device, dtype=dtype)

    prompt = "The capital of France is"
    input_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=model.device)
    max_new_tokens = 30
    cache = model.allocate_cache(batch_size=1, capacity=input_ids.size(1) + max_new_tokens - 1)
    generated = []
    for _ in range(max_new_tokens):
        next_ids = step(model, input_ids, cache)
        generated.append(next_ids)
        input_ids = next_ids[:, None]

    generated_ids = torch.cat(generated).tolist()
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    print(prompt + generated_text)


if __name__ == "__main__":
    main()
