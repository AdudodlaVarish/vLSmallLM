import unittest

import torch

from engine import decode_step


class DecodeStepTest(unittest.TestCase):
    def test_passes_context_and_selects_highest_scoring_token(self):
        received = []

        def next_logits(token_ids):
            received.append(list(token_ids))
            return torch.tensor([0.1, -0.4, 2.0])

        self.assertEqual(decode_step([1, 0], next_logits), 2)
        self.assertEqual(received, [[1, 0]])
