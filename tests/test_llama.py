import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from models.llama import Llama


class LlamaInferenceTest(unittest.TestCase):
    @torch.inference_mode()
    def test_batched_logits_match_reference_with_and_without_cache(self):
        config = LlamaConfig(
            vocab_size=32,
            hidden_size=64,
            intermediate_size=96,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            tie_word_embeddings=True,
            rope_parameters={
                "rope_type": "llama3",
                "rope_theta": 500_000.0,
                "factor": 32.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 8192,
            },
            max_position_embeddings=131072,
        )
        config._attn_implementation = "eager"
        reference = LlamaForCausalLM(config).eval()

        with TemporaryDirectory() as directory:
            reference.save_pretrained(directory)
            model = Llama(Path(directory) / "model.safetensors")
            tokens = torch.tensor([[1, 3, 5, 7, 9], [2, 4, 6, 8, 10]])
            expected = reference(input_ids=tokens, use_cache=False).logits

            full = model(tokens)
            self.assertIsNone(full.cache)
            torch.testing.assert_close(full.logits, expected)

            prefix = model(tokens[:, :2], use_cache=True)
            chunk = model(tokens[:, 2:4], cache=prefix.cache, use_cache=True)
            last = model(tokens[:, 4:], cache=chunk.cache, use_cache=True)
            cached_logits = torch.cat((prefix.logits, chunk.logits, last.logits), dim=1)
            torch.testing.assert_close(cached_logits, expected)
            self.assertEqual(prefix.cache[0][0].shape, (2, 2, 2, 16))
            self.assertEqual(last.cache[0][0].shape, (2, 2, 5, 16))
