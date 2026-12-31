import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts import compact_support as cs
from normal_parts.live_composition_check import review_compact


class CompactSupportTests(unittest.TestCase):
    def test_learn_unequal_counts_and_reject_swaps(self):
        expected = np.array([1, 3])
        self.assertEqual(cs.extra(np.array([1, 1, 1, 0, 0]), expected), 0)
        for labels in ([0, 1, 1, 1], [0, 0, 0, 1, 1], [0, 0, 1, 1, 1, 1]):
            self.assertIsNone(cs.extra(np.array(labels), expected))

    def test_footprint_follows_irregular_appearance(self):
        image = np.zeros((41, 41), "B")
        image[13:27, 15:18] = 210
        image[24:27, 15:25] = 210
        views = np.stack([np.roll(image, i, axis=1) for i in [-2, 0, 2]])
        template, mask = cs.footprint(views)
        self.assertEqual(int(mask.sum()), np.count_nonzero(image))
        self.assertEqual(cs.align(views[0], template), (2, 4))
        self.assertEqual(cs.align(views[2], template), (6, 4))

    def test_calibrated_excess(self):
        im = np.zeros((90, 120), "B")
        scores = np.array([[[30.0, 30.0, 5.0], [65.0, 30.0, 4.0], [90.0, 60.0, 3.0]]])

        def classify(patches):
            return np.array([[[1, 0], [0, 1], [1, 0]]])

        cal = (None, classify, {"threshold": 1}, None, 3.0)
        inventory = SimpleNamespace(resize=lambda x: x, calibration=cal)
        template = np.ones((33, 33), "f")
        model = cs.Support(
            inventory, np.ones(2, int), [(template, template.astype("B"))] * 2
        )
        with (
            patch.object(cs.counts, "scan", return_value=scores),
            patch.object(cs.counts, "patches", return_value=None),
        ):
            self.assertIsNone(model.propose(im))
            scores[0, 2, 2] = 3.1
            self.assertEqual(model.propose(im).sum(), 2 * 33**2)

    def test_replay_only_resolves_existing_disagreements(self):
        for mode, area in [("normal", 0), ("texture", 4), ("extra", 4), ("normal", 4)]:
            before = {"k": (10, [[0, area]])}
            after = {"k": (10, [[0, 0]])}
            review_compact(
                before, after, {"images": {"k": [mode, 10, 0, 0]}}, {"k": [10, 8, 9]}
            )
            self.assertEqual(
                after["k"][1][-1], [8, 9] if mode == "normal" and area else [0, 0]
            )
