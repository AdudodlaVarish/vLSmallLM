import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from src.engine import step
from src.models.llama import Llama
from src.scheduler import Scheduler, TokenEvent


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
        last_only = self.model(self.tokens, last_token_only=True)
        torch.testing.assert_close(last_only.logits, expected[:, -1:, :])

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
            step(self.model, self.tokens[:, :4], cache)
        self.assertEqual(cache.length, 2)
        torch.testing.assert_close(cache[0][0], initial_keys)

        cache.reset()
        restarted = self.model(self.tokens, cache=cache, use_cache=True)
        torch.testing.assert_close(restarted.logits, self.model(self.tokens).logits)
        self.assertEqual(cache.length, 5)
        self.assertEqual(cache[0][0].data_ptr(), pointer)

    @torch.inference_mode()
    def test_step_prefills_and_decodes_in_the_same_cache(self):
        input_ids = self.tokens[:, :2]
        context = input_ids
        cache = self.model.allocate_cache(batch_size=2, capacity=4)

        for expected_length in range(2, 5):
            expected_logits = self.reference(context, use_cache=False).logits
            next_ids = step(self.model, input_ids, cache)
            torch.testing.assert_close(next_ids, expected_logits[:, -1, :].argmax(dim=-1))
            self.assertEqual(cache.length, expected_length)
            input_ids = next_ids[:, None]
            context = torch.cat((context, input_ids), dim=1)

    def test_mixed_length_batch_matches_separate_decoding(self):
        slots = self.model.allocate_cache_slots(batch_size=2, capacity=8)
        contexts = [self.tokens[:1, :2], self.tokens[1:, :5]]
        first_tokens = [
            step(self.model, prompt, slots.slot(row)) for row, prompt in enumerate(contexts)
        ]
        next_ids = torch.cat(first_tokens)[:, None]
        storage = [slots.slot(row)[0][0].data_ptr() for row in range(2)]
        self.assertEqual(slots.lengths, (2, 5))

        for offset in range(1, 4):
            contexts = [
                torch.cat((context, next_ids[row:row + 1]), dim=1)
                for row, context in enumerate(contexts)
            ]
            expected = torch.cat([
                self.model(context, last_token_only=True).logits for context in contexts
            ])
            output = self.model(next_ids, cache=slots, use_cache=True, last_token_only=True)
            torch.testing.assert_close(output.logits, expected)
            self.assertIs(output.cache, slots)
            self.assertEqual(slots.lengths, (2 + offset, 5 + offset))
            next_ids = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)

        self.assertEqual([slots.slot(row)[0][0].data_ptr() for row in range(2)], storage)

    def test_mixed_length_decode_rejects_invalid_slot_state(self):
        slots = self.model.allocate_cache_slots(batch_size=2, capacity=3)
        step(self.model, self.tokens[:1, :3], slots.slot(0))

        with self.assertRaisesRegex(ValueError, "one input token per cache slot"):
            step(self.model, self.tokens[:, :2], slots)
        with self.assertRaisesRegex(ValueError, "prefill each cache slot"):
            step(self.model, self.tokens[:, :1], slots)
        self.assertEqual(slots.lengths, (3, 0))

        step(self.model, self.tokens[1:, :2], slots.slot(1))
        with self.assertRaisesRegex(ValueError, "KV cache needs 4 token slots"):
            step(self.model, self.tokens[:, :1], slots)
        self.assertEqual(slots.lengths, (3, 2))

    @torch.inference_mode()
    def test_scheduler_runs_requests_in_order_and_reuses_the_cache(self):
        scheduler = Scheduler(self.model)
        expected = []
        for prompt, token_limit in ((self.tokens[:1, :3], 3), (self.tokens[1:, :2], 2)):
            request_id = scheduler.submit(prompt[0].tolist(), token_limit)
            for token_index in range(token_limit):
                logits = self.reference(prompt, use_cache=False).logits
                next_ids = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                expected.append(TokenEvent(request_id, next_ids.item(), token_index == token_limit - 1))
                prompt = torch.cat((prompt, next_ids), dim=1)

        cache_lengths = []

        def track_step(model, input_ids, cache):
            cache_lengths.append(cache.length)
            return step(model, input_ids, cache)

        with (
            patch.object(self.model, "allocate_cache", wraps=self.model.allocate_cache) as allocate,
            patch("src.scheduler.step", side_effect=track_step),
        ):
            self.assertEqual([scheduler.tick() for _ in expected], expected)
            self.assertIsNone(scheduler.tick())
            allocate.assert_called_once()

        self.assertEqual(cache_lengths, [0, 3, 4, 0, 2])

    def test_scheduler_finishes_early_on_eos(self):
        prompt = self.tokens[:1]
        eos = self.model(prompt, last_token_only=True).logits.argmax(dim=-1).item()
        scheduler = Scheduler(self.model, eos_token_id=eos)
        request_id = scheduler.submit(prompt[0].tolist(), max_new_tokens=4)

        self.assertEqual(scheduler.tick(), TokenEvent(request_id, eos, finished=True))
        self.assertIsNone(scheduler.tick())

    def test_scheduler_rejects_invalid_requests_before_queueing(self):
        scheduler = Scheduler(self.model)
        for prompt, limit, message in (
            ([], 1, "at least one token"),
            ([1], 0, "positive integer"),
            ([1, 2], self.model.max_context_length, "context length"),
            ([-1], 1, "model vocabulary"),
        ):
            with self.subTest(prompt=prompt, limit=limit), self.assertRaisesRegex(ValueError, message):
                scheduler.submit(prompt, limit)
        self.assertIsNone(scheduler.tick())

    def test_scheduler_can_retry_a_failed_decode_step(self):
        prompt = self.tokens[:1]
        scheduler = Scheduler(self.model)
        scheduler.submit(prompt[0].tolist(), max_new_tokens=2)
        first = scheduler.tick()
        context = torch.cat((prompt, torch.tensor([[first.token_id]])), dim=1)
        expected = self.model(context, last_token_only=True).logits.argmax(dim=-1).item()

        def fail_after_forward(model, input_ids, cache):
            step(model, input_ids, cache)
            raise RuntimeError("decode failed after forward")

        with patch("src.scheduler.step", side_effect=fail_after_forward):
            with self.assertRaisesRegex(RuntimeError, "decode failed after forward"):
                scheduler.tick()

        self.assertEqual(scheduler.tick(), TokenEvent(first.request_id, expected, finished=True))
        self.assertIsNone(scheduler.tick())
