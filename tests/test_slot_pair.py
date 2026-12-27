import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.slot_insert import augment, dominant
from normal_parts.slot_pair import SlotInspector, choose, limits_from, match
from normal_parts.slot_pair_results import replay


class SlotPairTests(unittest.TestCase):
    def setUp(self):
        self.areas = dict.fromkeys(("softdiffwide", "basediffwide", "firmdiffwide"), 40)
        self.limits = dict.fromkeys(self.areas, 60)
        self.sizes = {"two": 120, "project": 150, "remaining": 50}

    def pick(self, score, prior=80, low=100):
        return choose(
            [[0.92, score]], self.sizes, 0.88, low, 100, self.areas, self.limits, prior
        )

    def test_find_visible_match_near_boundary(self):
        kernel = np.zeros((7, 7), "f")
        kernel[2:5, 1:5] = 1
        mask = np.zeros((16, 16), bool)
        mask[:3, :4] = True
        peak, found, pos, _ = match(mask, [(kernel, np.array([1.0, 0.0]))])
        self.assertAlmostEqual(peak, 1.0, places=5)
        self.assertEqual(pos, (2, 1))
        np.testing.assert_array_equal(found, mask)

    def test_second_match_controls_extent(self):
        self.assertEqual(self.pick(0.95), "visible")
        self.assertEqual(self.pick(0.81), "remaining")
        self.sizes["two"] = 250
        self.assertEqual(self.pick(0.81), "two")

    def test_need_evidence_to_replace_existing_warning(self):
        self.areas["softdiffwide"] = 60
        self.assertEqual(self.pick(0.95), "visible")
        self.areas["firmdiffwide"] = 61
        self.assertEqual(self.pick(0.95), "softdiffwide")
        self.assertEqual(self.pick(0.95, prior=200), "visible")
        self.assertEqual(self.pick(0.95, low=10), "visible")

    def test_calibration(self):
        self.assertEqual(
            limits_from([[1, 2, self.areas], [1, 2, self.limits]]), self.limits
        )
        with self.assertRaises(ValueError):
            limits_from([])

    def test_only_largest_cluster(self):
        x = np.zeros((30, 30), bool)
        self.assertFalse(dominant(x).any())
        x[2:5, 2:4] = True
        x[15:20, 15:20] = True
        self.assertEqual(dominant(x).sum(), 25)

    def test_artificial_shape_preserves_existing_object(self):
        patch = np.zeros((96, 96, 7), "B")
        patch[10:30, 10:40, 6] = 1
        for mode in (2, 3, 4):
            _, target = augment(patch, patch, np.random.default_rng(42), mode)
            self.assertTrue((target[10:30, 10:40] == 1).all())
            self.assertTrue((target == 2).any())
            self.assertFalse((patch[:, :, 6] == 2).any())

    @patch("normal_parts.slot_pair.SlotSurface.learn", return_value=None)
    def test_no_new_route_on_ineligible_collection(self, fit):
        self.assertIsNone(SlotInspector.learn([], [], 7))

    def test_replay_does_not_choose_using_truth(self):
        rows = {"t": {"i": [10, 7, 80]}}
        pairs = {
            "floor": 0.88,
            "images": {
                "i": [
                    10,
                    [[0.9, 0.95]],
                    {**{k: [1, v] for k, v in self.sizes.items()}, "visible": [0, 120]},
                ]
            },
        }
        insert = {
            "cal": [[1, 2, self.limits]],
            "images": {"i": [10, 100, 120, {k: [1, v] for k, v in self.areas.items()}]},
        }
        data = {"t": [pairs, insert]}
        eligible = {"t": {"mass": 100}}
        self.assertEqual(replay(rows, data, eligible)["t"]["i"], [10, 0, 120])
        self.assertEqual(rows["t"]["i"], [10, 7, 80])
        insert["images"]["i"][0] = 11
        with self.assertRaises(ValueError):
            replay(rows, data, eligible)
