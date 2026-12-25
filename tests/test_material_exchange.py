import unittest

import numpy as np

from normal_parts.material_exchange import choose, simulate_partial, tiles
from normal_parts.material_exchange_results import compare


class TestExchange(unittest.TestCase):
    def test_synthetic_conservation(self):
        data = np.zeros((4, 2, 6, 2))
        data[..., 0] = 1
        values, y = simulate_partial(data, 42)
        pairs = values.reshape(-1, 2, 2)
        positive = pairs[y > 0]
        np.testing.assert_allclose(positive.sum(2), 1)
        self.assertTrue((positive > 0).all())
        self.assertTrue((pairs[y == 0].sum(2) < 0.9).any())
        self.assertTrue((pairs[y == 0, :, 0] == 0).any())
        self.assertTrue((pairs[y == 0, :, 1] == 0).any())

    def test_partition(self):
        mask = np.zeros((14, 17), bool)
        mask[2:10, 1:11] = True
        groups = tiles(mask, 7)
        self.assertEqual(len(groups), 6)
        np.testing.assert_array_equal(
            np.sort(np.concatenate(groups)), np.flatnonzero(mask)
        )

    def test_agreement(self):
        candidates = {
            0: ([1, 0.01, 4], [0, 0.05, 1], None, None),
            1: ([-1, 0.3, 2], [0, 0.05, 0], None, None),
        }
        self.assertEqual(choose(candidates, "partial"), 0)
        self.assertEqual(choose(candidates, "bidirectional"), 1)
        self.assertIsNone(choose(candidates, "agreement"))

    def test_compare(self):
        prior = {"a": [10, 5, 6], "b": [0, 0, 0]}
        record = {
            "pairs": [[0, 1]],
            "limits": [[0, 0.2, 0, 3]],
            "images": {
                "a": [
                    10,
                    {
                        "0": [
                            [1, 0.3, 3],
                            [[0.4, 0.6], [0.6, 0.4]],
                            {"whole": [10, 15], "visible": [8, 9], "union": [10, 19]},
                        ]
                    },
                ],
                "b": [0, {}],
            },
        }
        rows = compare(prior, record)
        self.assertEqual(rows["bidirectional_visible"]["a"], [10, 8, 9])
        self.assertEqual(rows["before"], prior)
        record["images"]["a"][1]["0"][2]["whole"] = [11, 11]
        with self.assertRaises(ValueError):
            compare(prior, record)

    def test_synthetic_calibration(self):
        from normal_parts.material_exchange import select

        limits = [0, 0.03, -12, 6]
        self.assertTrue(select([0, 0.05, -2], limits, "calibrated"))
        self.assertFalse(select([0, 0.02, -2], limits, "calibrated"))
        self.assertFalse(select([0, 0.05, -3], limits, "calibrated"))

    def test_live_selection(self):
        from unittest.mock import Mock

        from normal_parts.material_exchange import ExchangeDetector

        prior, model = Mock(), Mock()
        im = np.zeros((4, 4, 3), np.uint8)
        mask = im[:, :, 0] == 0
        prior.predict.return_value = ~mask
        detector = ExchangeDetector(prior, model)
        model.candidates.return_value = {
            (0, 2): ([0, 0.1, 3], [0, 0.05, -8, 5], None, {"union": mask})
        }
        self.assertIs(detector.predict(im), mask)
        prior.predict.assert_not_called()
        model.candidates.return_value = {}
        self.assertFalse(detector.predict(im).any())
