import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from engine import (
    batched_cached_decode_step,
    batched_generate,
    cached_generate,
    generate,
    greedy_decode_step,
)


class DecodeStepTest(unittest.TestCase):
    def test_passes_context_and_selects_highest_scoring_token(self):
        model = Mock(device=torch.device("cpu"))
        model.return_value = SimpleNamespace(
            logits=torch.tensor([
                [[9.0, 0.0, 0.0], [0.1, -0.4, 2.0]]
            ]),
        )

        self.assertEqual(greedy_decode_step(model, [1, 0]), 2)
        self.assertEqual(
            model.call_args.kwargs["input_ids"].tolist(), [[1, 0]]
        )
        self.assertFalse(model.call_args.kwargs["use_cache"])

    def test_batched_step_selects_each_rows_last_position(self):
        model = Mock(device=torch.device("cpu"))
        input_ids = torch.tensor([[0, 1], [1, 0]])
        cache = object()

        model.return_value = SimpleNamespace(
            logits=torch.tensor([
                [[9.0, 0.0], [0.0, 2.0]],
                [[0.0, 9.0], [3.0, 0.0]],
            ]),
            cache=cache,
        )

        next_ids, returned_cache = batched_cached_decode_step(
            model, input_ids, cache=cache
        )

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

    @patch("engine.batched_generate")
    def test_cached_generation_returns_flat_list_and_cache(self, mock_generate):
        model = Mock(device=torch.device("cpu"))
        cache = object()

        mock_generate.return_value = (
            torch.tensor([[2, 3]]),
            cache,
        )

        generated_ids, returned_cache = cached_generate(
            model, [1, 0], 2
        )

        self.assertEqual(generated_ids, [2, 3])
        self.assertIs(returned_cache, cache)

        mock_generate.assert_called_once()

        self.assertEqual(
            mock_generate.call_args.args[1].tolist(), [[1, 0]]
        )

    @patch("engine.batched_cached_decode_step")
    def test_batched_generation_keeps_tokens_in_their_request_rows(
        self, mock_decode
    ):
        prefill_cache = object()
        decode_cache = object()

        mock_decode.side_effect = [
            (torch.tensor([2, 3]), prefill_cache),
            (torch.tensor([4, 5]), decode_cache),
        ]

        prompt_batch = torch.tensor([[0, 1], [1, 0]])

        generated_ids, returned_cache = batched_generate(
            None, prompt_batch, 2
        )

        self.assertEqual(generated_ids.tolist(), [[2, 4], [3, 5]])
        self.assertIs(returned_cache, decode_cache)

        self.assertTrue(
            torch.equal(
                mock_decode.call_args_list[0].args[1],
                prompt_batch,
            )
        )

        self.assertEqual(
            mock_decode.call_args_list[1].args[1].tolist(),
            [[2], [3]],
        )

        self.assertIs(mock_decode.call_args_list[0].args[2], None)
        self.assertIs(mock_decode.call_args_list[1].args[2], prefill_cache)
        self.assertEqual(mock_decode.call_count, 2)

    def test_batched_generation_zero_new_tokens(self):
        model = Mock(device=torch.device("cpu"))
        prompt_batch = torch.tensor([[0, 1], [1, 0]])
        cache = object()

        generated_ids, returned_cache = batched_generate(
            model, prompt_batch, 0, cache
        )

        self.assertEqual(generated_ids.shape, (2, 0))
        self.assertIs(returned_cache, cache)


if __name__ == "__main__":
    unittest.main()