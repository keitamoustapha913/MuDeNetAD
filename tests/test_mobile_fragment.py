import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.mobile_fragment import choose, connected, limits_from, predict
from normal_parts.mobile_fragment_results import replay


class FragmentTests(unittest.TestCase):
    def setUp(self):
        self.cal = [[600, 130, 0.7, -2, False], [1000, 150, 0.9, 1, True]]
        self.limits = limits_from(self.cal, 20)

    def test_dim_fragment_needs_normal_inventory_agreement(self):
        self.assertEqual(
            choose([300, 110, 0.9, -1, False], self.limits, 0), "broad_pad"
        )
        for stats in (
            [300, 110, 0.7, -1, False],
            [300, 130, 0.9, -1, False],
            [199, 110, 0.9, -1, False],
        ):
            self.assertIsNone(choose(stats, self.limits, 0))
        self.assertIsNone(choose([300, 110, 0.9, -1, False], self.limits, 1000))

    def test_spare_must_be_near_and_small(self):
        self.assertEqual(choose([400, 150, 0.7, 2, True], self.limits, 0), "narrow")
        self.assertEqual(choose([400, 150, 0.7, 2, True], self.limits, 800), "padded")
        for stats in (
            [400, 150, 0.7, 2, False],
            [800, 150, 0.7, 2, True],
            [400, 150, 0.7, 0, True],
        ):
            self.assertIsNone(choose(stats, self.limits, 0))

    def test_follow_local_support_only(self):
        mask = np.zeros((80, 80), bool)
        mask[10:20, 10:20] = True
        active = np.zeros_like(mask)
        active[10:20, 24:30] = True
        active[50:60, 50:60] = True
        z = connected(active, mask)
        self.assertEqual(z.sum(), 60)
        self.assertFalse(connected(active, mask & False).any())

    def test_need_normal_residuals(self):
        with self.assertRaises(ValueError):
            limits_from([[10, 90, 0.5, 1, True]], 20)

    @patch("normal_parts.mobile_fragment.options")
    @patch("normal_parts.mobile_fragment.residual")
    def test_empty_proposal_preserves_prior(self, measure, opts):
        prior = np.eye(30, dtype=bool)
        measure.return_value = ([400, 150, 0.7, 2, True], prior)
        opts.return_value = {"padded": np.zeros_like(prior)}
        self.assertIs(predict(None, None, None, None, self.limits, None, prior), prior)

    def test_replay_checks_counts_and_leaves_prior_unmodified(self):
        rows = {"p": {"x": [500, 0, 0]}}
        opts = {"raw": [200, 300], "broad_pad": [400, 450]}
        data = {
            "p": {
                "cal": self.cal,
                "radius": 20,
                "images": {"x": [500, [300, 110, 0.9, -1, False], opts]},
            }
        }
        self.assertEqual(replay(rows, data)["p"]["x"], [500, 400, 450])
        self.assertEqual(rows["p"]["x"], [500, 0, 0])
        opts["raw"][1] = 350
        with self.assertRaises(ValueError):
            replay(rows, data)
