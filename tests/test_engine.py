import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from src.engine import step


class StepTest(unittest.TestCase):
    def test_selects_one_token_per_row_from_last_token_logits(self):
        model = Mock(return_value=SimpleNamespace(
            logits=torch.tensor([[[0.0, 2.0]], [[3.0, 0.0]]]),
        ))
        input_ids = torch.tensor([[0, 1], [1, 0]])
        cache = object()

        self.assertEqual(step(model, input_ids, cache).tolist(), [1, 0])
        model.assert_called_once_with(input_ids, cache=cache, use_cache=True, last_token_only=True)

    def test_requires_a_caller_owned_cache(self):
        model = Mock()
        with self.assertRaisesRegex(ValueError, "caller-owned KV cache"):
            step(model, torch.tensor([[1]]), None)
        model.assert_not_called()
