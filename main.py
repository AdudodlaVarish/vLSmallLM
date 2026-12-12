from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from src.models.llama import Llama
from src.scheduler import Scheduler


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
    prompt_ids = tokenizer.encode(prompt)
    max_new_tokens = 30
    scheduler = Scheduler(
        model, capacity=len(prompt_ids) + max_new_tokens - 1, eos_token_id=tokenizer.eos_token_id
    )
    scheduler.submit(prompt_ids, max_new_tokens)
    generated_ids = []
    while (events := scheduler.tick()) is not None:
        generated_ids.extend(event.token_id for event in events)

    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    print(prompt + generated_text)


if __name__ == "__main__":
    main()
