import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import mixture_depletion as model
from normal_parts.mixture_depletion_results import compare


class MixtureTests(unittest.TestCase):
    def test_partial_loss_preserves_other_ratios(self):
        x = torch.tensor([[0.2, 0.3, 0.5], [0.4, 0.4, 0.2]])
        y = model.deplete(x, torch.tensor([1, 0]), torch.tensor([0.5, 0.5]))
        torch.testing.assert_close(y.sum(1), torch.ones(2))
        torch.testing.assert_close(y[0, 0] / y[0, 2], x[0, 0] / x[0, 2])
        self.assertLess(y[0, 1], x[0, 1])
        self.assertLess(y[1, 0], x[1, 0])
        self.assertAlmostEqual(x[0, 1].item(), 0.3)

    def test_decisions_are_independent(self):
        self.assertEqual(
            model.roles([(1, 0.49), (3, 0.54), (7, None)], [1, 2, 6]),
            ([1], [1, 2], [2, 3]),
        )

    def test_live_preservation_and_coordinates(self):
        labels = np.array([[0, 1], [2, 2]])
        model_data = labels, [(None, None, 1, None), (None, None, 2, None)]
        with (
            patch.object(model, "learn", return_value=model_data),
            patch.object(
                model, "inspect", return_value=[(0, 0.1), (3, 0.53)]
            ) as inspect,
        ):
            predict = model.inspector(None, 42)
            old = np.zeros((4, 4), bool)
            out = predict(None, old)
            self.assertTrue(out[2:].all())
            self.assertFalse(out[:2].any())
            self.assertIs(predict(None, out), out)
            inspect.assert_called_once()

    def test_replay_checks_earlier_rule_and_areas(self):
        base = {"x": (8, [[0, 0]])}
        old = {"areas": [3, 4], "images": {}}
        data = {
            "areas": [3, 4],
            "limits": [1],
            "test": {"x": [[[2, 0.54]], [None, [8, 4, 6], [8, 4, 6]]]},
        }
        self.assertEqual(
            compare(base, old, data)["x"][1], [[0, 0], [0, 0], [4, 6], [4, 6]]
        )
        data["test"]["x"][1][-1] = [8, 7, 6]
        with self.assertRaisesRegex(ValueError, "counts"):
            compare(base, old, data)
        data["test"]["x"][0][0][1] = 0.4
        with self.assertRaisesRegex(ValueError, "original"):
            compare(base, old, data)
