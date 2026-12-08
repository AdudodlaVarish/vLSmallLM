import unittest
from unittest.mock import patch

import torch

from engine import decode_step, generate


class DecodeStepTest(unittest.TestCase):
    def test_passes_context_and_selects_highest_scoring_token(self):
        received = []

        def next_logits(token_ids):
            received.append(list(token_ids))
            return torch.tensor([0.1, -0.4, 2.0])

        self.assertEqual(decode_step([1, 0], next_logits), 2)
        self.assertEqual(received, [[1, 0]])

    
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