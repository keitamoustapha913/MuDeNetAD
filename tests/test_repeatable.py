import unittest
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.repeatable import Distribution, RepeatableInspector, partition
from normal_parts.repeatable_results import replay


class TestRepeatable(unittest.TestCase):
    def test_require_held_agreement(self):
        x = np.ones((4, 24, 24, 1), "f")
        x[:, :, :12] *= -1
        mask = np.ones((24, 24), bool)
        net = torch.nn.Identity()
        score, pieces = partition(net, x, x, mask)
        self.assertAlmostEqual(score, 1.0)
        self.assertEqual(len(pieces), 2)
        np.testing.assert_array_equal(sum(m.astype(int) for m in pieces), mask)
        self.assertEqual(len(partition(net, x, -x, mask)[1]), 1)
        self.assertEqual(len(partition(net, x, np.ones_like(x), mask)[1]), 1)

    def test_shift(self):
        x = np.random.default_rng(42).standard_normal((30, 12, 12, 3)).astype("f")
        model = Distribution(x[:20], x[20:], np.ones((12, 12), bool))
        self.assertLessEqual(model.score(x[20]), 1.00001)
        self.assertGreater(model.score(x[20] + 2), 1)

    def test_replay(self):
        rows = {"a": {"k": [100, 30, 50]}, "b": {}}
        data = {"a": {"images": {"k": [100, {"x": [70, 80]}]}}, "b": None}
        self.assertEqual(replay(rows, data, "x", "replace")["a"]["k"], [100, 70, 80])
        self.assertEqual(replay(rows, data, "x", "smaller"), rows)
        data["a"]["images"].clear()
        with self.assertRaises(ValueError):
            replay(rows, data, "x", "replace")

    def test_predict(self):
        prior, model = Mock(), Mock()
        inspector = RepeatableInspector(prior, model)
        model.options.return_value = {}, {}
        self.assertIs(inspector.predict(None), prior.predict.return_value)
        model.options.return_value = {}, {"core_1": "result"}
        self.assertEqual(inspector.predict(None), "result")

    def test_interior_drops_boundary(self):
        from normal_parts.repeatable import interior

        mask = np.zeros((30, 30), bool)
        mask[5:25, 5:25] = True
        core = interior(mask)
        self.assertTrue(core[15, 15])
        self.assertFalse(core[5, 15])
        self.assertFalse((core & ~mask).any())
