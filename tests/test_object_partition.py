import unittest

import numpy as np
import torch

from normal_parts.object_partition import appearances, learn_types


class TestPartition(unittest.TestCase):
    def test_arrangement(self):
        x = np.zeros((32, 32, 3), "uint8")
        x[8:24, 8:24] = 255
        model = (torch.nn.Identity(), torch.zeros(11), torch.ones(11))
        a = appearances([x, 255 - x], model)
        np.testing.assert_allclose(a["average"][0, :3], -0.502, atol=0.01)
        self.assertEqual(a["layout"].shape, (2, 176))
        self.assertFalse(np.allclose(a["layout"][0], a["layout"][1]))

    def test_discover(self):
        rng = np.random.default_rng(42)
        x = np.stack(
            [
                rng.permutation([[0.1, 0.9], [0.9, 0.1], [0.1, 0.9], [0.9, 0.1]])
                for _ in range(160)
            ]
        )
        state = torch.get_rng_state()
        net, report = learn_types(x[:100], x[100:], 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertIsNotNone(net)
        self.assertEqual(report["expected"], [2, 2])
        self.assertLess(report["shuffle_max"], report["valid"])

    def test_selective_replacement(self):
        from unittest.mock import Mock

        from normal_parts.object_partition import PartitionInspector

        prior, model = Mock(), Mock()
        inspector = PartitionInspector(prior, model)
        for key in ("layout", "extra", "average"):
            model.masks.return_value = {key: np.ones((2, 2), bool)}
            self.assertIs(inspector.predict(None), prior.predict.return_value)
        for key in ("short", "layout_confident"):
            mask = np.ones((2, 2), bool)
            model.masks.return_value = {key: mask}
            self.assertIs(inspector.predict(None), mask)
        self.assertIs(
            PartitionInspector(prior, None).predict(None), prior.predict.return_value
        )
