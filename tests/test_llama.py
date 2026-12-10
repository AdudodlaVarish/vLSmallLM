import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from engine import batched_generate
from models.llama import Llama


class LlamaInferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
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
        cls.reference = LlamaForCausalLM(config).eval()
        directory = TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.reference.save_pretrained(directory.name)
        cls.model = Llama(Path(directory.name) / "model.safetensors")
        cls.tokens = torch.tensor([[1, 3, 5, 7, 9], [2, 4, 6, 8, 10]])

    @torch.inference_mode()
    def test_batched_logits_match_reference_with_and_without_cache(self):
        expected = self.reference(input_ids=self.tokens, use_cache=False).logits
        full = self.model(self.tokens)
        self.assertIsNone(full.cache)
        torch.testing.assert_close(full.logits, expected)

        cache = self.model.allocate_cache(batch_size=2, capacity=5)
        prefix = self.model(self.tokens[:, :2], cache=cache, use_cache=True)
        self.assertIs(prefix.cache, cache)
        self.assertEqual(cache[0][0].shape, (2, 2, 2, 16))
        pointers = [tensor.data_ptr() for layer in cache for tensor in layer]

        chunk = self.model(self.tokens[:, 2:4], cache=cache, use_cache=True)
        last = self.model(self.tokens[:, 4:], cache=cache, use_cache=True)
        cached_logits = torch.cat((prefix.logits, chunk.logits, last.logits), dim=1)
        torch.testing.assert_close(cached_logits, expected)
        self.assertIs(last.cache, cache)
        self.assertEqual(cache.length, 5)
        self.assertEqual([tensor.data_ptr() for layer in cache for tensor in layer], pointers)

    def test_fixed_cache_capacity_and_reset(self):
        cache = self.model.allocate_cache(batch_size=2, capacity=5)
        self.model(self.tokens[:, :2], cache=cache, use_cache=True)
        initial_keys = cache[0][0].clone()
        pointer = cache[0][0].data_ptr()

        with self.assertRaisesRegex(ValueError, "KV cache needs 6 token slots"):
            batched_generate(self.model, self.tokens[:, 2:], max_new_tokens=2, cache=cache)
        self.assertEqual(cache.length, 2)
        torch.testing.assert_close(cache[0][0], initial_keys)

        cache.reset()
        restarted = self.model(self.tokens, cache=cache, use_cache=True)
        torch.testing.assert_close(restarted.logits, self.model(self.tokens).logits)
        self.assertEqual(cache.length, 5)
        self.assertEqual(cache[0][0].data_ptr(), pointer)

    def test_generation_preallocates_and_can_resume(self):
        prompt = self.tokens[:, :2]
        expected, _ = batched_generate(self.model, prompt, max_new_tokens=6)

        first, cache = batched_generate(self.model, prompt, max_new_tokens=2)
        self.assertEqual(cache.capacity, 3)
        self.assertEqual(cache.length, 3)

        rest, returned_cache = batched_generate(
            self.model, first[:, -1:], max_new_tokens=4, cache=cache
        )
        torch.testing.assert_close(torch.cat((first, rest), dim=1), expected)
        self.assertIs(returned_cache, cache)
        self.assertEqual(cache.length, 7)
