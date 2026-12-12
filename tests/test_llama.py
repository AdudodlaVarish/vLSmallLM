import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import LlamaConfig, LlamaForCausalLM

from src.engine import prefill_chunk, step
from src.models.llama import Llama, grouped_query_attention, prefill_attention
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
        cls.checkpoint = Path(directory.name) / "model.safetensors"
        cls.model = Llama(cls.checkpoint)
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

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.backends.cuda.is_flash_attention_available()
        and torch.cuda.get_device_capability()[0] >= 8,
        "requires CUDA FlashAttention",
    )
    def test_flash_prefill_matches_dense_logits_for_full_and_cached_chunks(self):
        model = Llama(self.checkpoint, device="cuda", dtype=torch.float16)
        tokens = self.tokens.to(model.device)

        def dense_attention(q, k, v):
            positions = torch.arange(q.size(-2), device=q.device)[:, None]
            keys = torch.arange(k.size(-2), device=q.device)
            return grouped_query_attention(q, k, v, keys > positions)

        with patch("src.models.llama.prefill_attention", side_effect=dense_attention):
            expected = model(tokens).logits

        cache = model.allocate_cache(batch_size=2, capacity=8)
        with (
            sdpa_kernel(SDPBackend.FLASH_ATTENTION),
            patch("src.models.llama.prefill_attention", wraps=prefill_attention) as fused,
        ):
            full = model(tokens).logits
            prefix = model(tokens[:, :2], cache=cache, use_cache=True).logits
            chunk = model(tokens[:, 2:], cache=cache, use_cache=True).logits

        self.assertEqual(fused.call_count, 3 * model.num_layers)
        self.assertEqual(cache.length, 5)
        torch.testing.assert_close(full, expected, atol=0.002, rtol=0.02)
        torch.testing.assert_close(torch.cat((prefix, chunk), dim=1), expected, atol=0.002, rtol=0.02)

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
    def test_scheduler_batches_requests_and_reuses_a_slot_while_another_is_active(self):
        scheduler = Scheduler(self.model, capacity=8)
        expected = []
        for prompt, token_limit in (
            (self.tokens[:1, :4], 5),
            (self.tokens[1:, :2], 2),
            (self.tokens[1:, 2:], 5),
        ):
            request_id = scheduler.submit(prompt[0].tolist(), token_limit)
            events = []
            for token_index in range(token_limit):
                logits = self.reference(prompt, use_cache=False).logits
                next_ids = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                events.append(TokenEvent(request_id, next_ids.item(), token_index == token_limit - 1))
                prompt = torch.cat((prompt, next_ids), dim=1)
            expected.append(events)

        first, second, third = expected
        rounds = [
            [first[0]], [second[0]], [first[1], second[1]], [third[0]],
            [first[2], third[1]], [first[3], third[2]], [first[4], third[3]], [third[4]],
        ]
        with patch("src.scheduler.step", wraps=step) as run_step:
            self.assertEqual([scheduler.tick() for _ in rounds], rounds)
            self.assertIsNone(scheduler.tick())

        caches = [call.args[2] for call in run_step.call_args_list]
        self.assertIs(caches[1], caches[3])
        self.assertIs(caches[1], caches[-1])
        self.assertIs(caches[2].slot(1), caches[1])

    def test_scheduler_gives_decode_a_turn_between_short_prefills(self):
        scheduler = Scheduler(self.model, capacity=4)
        first = scheduler.submit([1], max_new_tokens=3)
        second = scheduler.submit([2], max_new_tokens=1)
        third = scheduler.submit([3], max_new_tokens=1)

        order = [scheduler.tick()[0].request_id for _ in range(5)]
        self.assertEqual(order, [first, second, first, third, first])
        self.assertIsNone(scheduler.tick())

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_graph_decode_matches_eager_when_requests_join_and_leave(self):
        model = Llama(self.checkpoint, device="cuda", dtype=torch.float16)
        graph = Scheduler(model, capacity=8, prefill_chunk_size=2)
        eager = Scheduler(model, capacity=8, prefill_chunk_size=2, use_cuda_graphs=False)

        def submit(prompt, max_new_tokens):
            self.assertEqual(graph.submit(prompt, max_new_tokens), eager.submit(prompt, max_new_tokens))

        def tick(lengths):
            self.assertEqual(graph.tick(), eager.tick())
            self.assertEqual(graph._cache.lengths, lengths)
            self.assertEqual(eager._cache.lengths, lengths)
            for slot in range(2):
                for graph_layer, eager_layer in zip(graph._cache.slot(slot), eager._cache.slot(slot)):
                    torch.testing.assert_close(graph_layer, eager_layer, atol=0.003, rtol=0.02)

        first, second = graph._decode_graphs
        with (
            patch.object(first, "replay", wraps=first.replay) as first_replay,
            patch.object(second, "replay", wraps=second.replay) as second_replay,
        ):
            submit([1, 3, 5], 6)
            for lengths in ((2, 0), (3, 0), (4, 0)):
                tick(lengths)

            submit([2, 4, 6, 8], 2)
            for lengths in ((4, 2), (5, 2), (5, 4), (6, 0), (7, 0), (0, 0)):
                tick(lengths)
            self.assertEqual(first_replay.call_count, 4)
            second_replay.assert_not_called()

            submit([5, 7], 2)
            submit([6, 8], 3)
            for lengths in ((2, 0), (2, 2), (0, 3), (0, 0)):
                tick(lengths)
            self.assertEqual(first_replay.call_count, 4)
            second_replay.assert_called_once()
            self.assertIsNone(graph.tick())
            self.assertIsNone(eager.tick())

    def test_scheduler_interleaves_prefill_chunks_with_decode(self):
        scheduler = Scheduler(self.model, capacity=8, prefill_chunk_size=2)
        baseline = Scheduler(self.model, capacity=8)
        short_prompt = self.tokens[0, :2].tolist()
        long_prompt = self.tokens[1].tolist()

        short = scheduler.submit(short_prompt, max_new_tokens=5)
        rounds = [scheduler.tick()]
        long = scheduler.submit(long_prompt, max_new_tokens=2)
        with patch("src.scheduler.prefill_chunk", wraps=prefill_chunk) as append_chunk:
            while (events := scheduler.tick()) is not None:
                rounds.append(events)

        self.assertEqual(
            [[event.request_id for event in events] for events in rounds],
            [[short], [], [short], [], [short], [long], [short, long], [short]],
        )
        self.assertEqual(
            [call.args[1].tolist() for call in append_chunk.call_args_list],
            [[long_prompt[:2]], [long_prompt[2:4]]],
        )

        baseline.submit(short_prompt, max_new_tokens=5)
        (first,) = baseline.tick()
        baseline.submit(long_prompt, max_new_tokens=2)
        expected = {short: [first], long: []}
        while (events := baseline.tick()) is not None:
            for event in events:
                expected[event.request_id].append(event)

        for request_id in (short, long):
            actual = [event for events in rounds for event in events if event.request_id == request_id]
            self.assertEqual(actual, expected[request_id])

    def test_scheduler_can_retry_a_failed_prefill_chunk(self):
        scheduler = Scheduler(self.model, capacity=5, prefill_chunk_size=2)
        prompt = self.tokens[:1]
        request_id = scheduler.submit(prompt[0].tolist(), max_new_tokens=1)
        expected = self.model(prompt, last_token_only=True).logits.argmax(dim=-1).item()
        self.assertEqual(scheduler.tick(), [])

        def fail_after_forward(model, input_ids, cache):
            prefill_chunk(model, input_ids, cache)
            raise RuntimeError("prefill failed after forward")

        with patch("src.scheduler.prefill_chunk", side_effect=fail_after_forward):
            with self.assertRaisesRegex(RuntimeError, "prefill failed after forward"):
                scheduler.tick()

        self.assertEqual(scheduler.tick(), [])
        self.assertEqual(scheduler.tick(), [TokenEvent(request_id, expected, finished=True)])
        self.assertIsNone(scheduler.tick())

    def test_scheduler_finishes_early_on_eos(self):
        prompt = self.tokens[:1]
        eos = self.model(prompt, last_token_only=True).logits.argmax(dim=-1).item()
        scheduler = Scheduler(self.model, capacity=8, eos_token_id=eos)
        request_id = scheduler.submit(prompt[0].tolist(), max_new_tokens=4)

        self.assertEqual(scheduler.tick(), [TokenEvent(request_id, eos, finished=True)])
        self.assertIsNone(scheduler.tick())

    def test_scheduler_rejects_invalid_requests_before_queueing(self):
        scheduler = Scheduler(self.model, capacity=8)
        for prompt, limit, message in (
            ([], 1, "at least one token"),
            ([1], 0, "positive integer"),
            ([1, 2], 8, "cache slot capacity"),
            ([-1], 1, "model vocabulary"),
        ):
            with self.subTest(prompt=prompt, limit=limit), self.assertRaisesRegex(ValueError, message):
                scheduler.submit(prompt, limit)
        self.assertIsNone(scheduler.tick())

    def test_scheduler_can_retry_a_failed_batched_decode_step(self):
        scheduler = Scheduler(self.model, capacity=5)
        prompts = [self.tokens[:1, :4], self.tokens[1:, :2]]
        for prompt in prompts:
            scheduler.submit(prompt[0].tolist(), max_new_tokens=2)

        expected = []
        for prompt in prompts:
            (first,) = scheduler.tick()
            context = torch.cat((prompt, torch.tensor([[first.token_id]])), dim=1)
            token_id = self.model(context, last_token_only=True).logits.argmax(dim=-1).item()
            expected.append(TokenEvent(first.request_id, token_id, finished=True))

        def fail_after_forward(model, input_ids, cache):
            step(model, input_ids, cache)
            raise RuntimeError("decode failed after forward")

        with patch("src.scheduler.step", side_effect=fail_after_forward):
            with self.assertRaisesRegex(RuntimeError, "decode failed after forward"):
                scheduler.tick()

        self.assertEqual(scheduler.tick(), expected)
        self.assertIsNone(scheduler.tick())
