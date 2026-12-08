import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from engine import generate


model_id = "meta-llama/Llama-3.2-1B"

device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(model_id)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    dtype=torch.float16 if device == "cuda" else torch.float32
).to(device)

model.eval()

prompt = "The capital of France is"
prompt_ids = tokenizer.encode(prompt)

generated_ids = generate(
    model,
    prompt_ids,
    max_new_tokens=30
)

generated_text = tokenizer.decode(
    generated_ids,
    skip_special_tokens=True
)

print(prompt + generated_text)