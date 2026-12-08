import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from engine import batched_cached_decode_step, cached_generate, decode_step, generate


class DecodeStepTest(unittest.TestCase):
    def test_passes_context_and_selects_highest_scoring_token(self):
        received = []

        def next_logits(token_ids):
            received.append(list(token_ids))
            return torch.tensor([0.1, -0.4, 2.0])

        self.assertEqual(decode_step([1, 0], next_logits), 2)
        self.assertEqual(received, [[1, 0]])

    def test_batched_step_selects_each_rows_last_position(self):
        model = Mock(device=torch.device("cpu"))
        input_ids = torch.tensor([[0, 1], [1, 0]])
        cache = object()
        model.return_value = SimpleNamespace(
            logits=torch.tensor([[[9.0, 0.0], [0.0, 2.0]], [[0.0, 9.0], [3.0, 0.0]]]),
            cache=cache,
        )

        next_ids, returned_cache = batched_cached_decode_step(model, input_ids, cache=cache)

        self.assertEqual(next_ids.tolist(), [1, 0])
        self.assertIs(returned_cache, cache)
        self.assertIs(model.call_args.kwargs["cache"], cache)
        self.assertTrue(model.call_args.kwargs["use_cache"])

    
class GenerateTest(unittest.TestCase):
    @patch("engine.greedy_decode_step")
    def test_generates_new_tokens(self, mock_decode):
        mock_decode.side_effect = lambda model, ids: ids[-1] + 1

        prompt_ids = [1, 2, 3]

        result = generate(None, prompt_ids, max_new_tokens=3)

        self.assertEqual(result, [4, 5, 6])
        self.assertEqual(prompt_ids, [1, 2, 3])
        self.assertEqual(mock_decode.call_count, 3)

    def test_zero_new_tokens(self):
        self.assertEqual(generate(None, [1, 2, 3], 0), [])

    @patch("engine.cached_decode_step")
    def test_cached_generation_carries_cache_and_returns_every_token(self, mock_decode):
        prefill_cache, decode_cache = object(), object()
        mock_decode.side_effect = [(2, prefill_cache), (3, decode_cache)]

        result = cached_generate(None, [1, 0], 2)

        self.assertEqual(result, ([2, 3], decode_cache))
        self.assertEqual(
            [call.args[1] for call in mock_decode.call_args_list], [[1, 0], [2]]
        )
        self.assertIs(mock_decode.call_args_list[1].kwargs["cache"], prefill_cache)
