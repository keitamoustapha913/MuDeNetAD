import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.detail_progress import replay
from normal_parts.paired_detail import DetailInspector, accepted, proposals
from normal_parts.start_votes import STARTS, counts, evaluate, histogram
from normal_parts.warning_cache import score


class DetailTest(unittest.TestCase):
    def test_self_and_normal_control(self):
        self.assertTrue(accepted(0.8, 0.85, [0.2, 0.7, 0.9]))
        self.assertFalse(accepted(0.8, 0.95, [0.2, 0.7, 0.9]))
        self.assertFalse(accepted(0.8, 0.85, [0.2, 0.8, 0.9]))

    def test_rotated_copy(self):
        image = np.zeros((90, 90, 3), np.uint8)
        tile = np.random.default_rng(42).integers(0, 255, (20, 20, 3), dtype=np.uint8)
        image[30:50, 15:35] = tile
        image[30:50, 42:62] = tile[::-1, ::-1]
        prior = np.zeros(image.shape[:2], bool)
        prior[30:50, 15:35] = True
        found = next(m for name, _, _, m in proposals(image, prior) if name == "1_3")
        self.assertTrue(found[30:50, 42:62].all())

    def test_inventory(self):
        prior = Mock()
        mask = np.ones((7, 7), bool)
        prior.predict.return_value = mask
        inventory = Mock()
        inventory.predict.return_value = mask
        self.assertIs(DetailInspector(prior, inventory, [1]).predict(None), mask)

    def test_replay_validates_counts(self):
        record = {"match": 0.8, "free": 0.82, "refs": [0.5] * 72, "union": [20, 14, 18]}
        old = {"a": [20, 7, 10]}
        guard = {"a": [20, 0, 0]}
        self.assertEqual(replay(old, guard, {"a": record})["0"]["a"], record["union"])
        record["union"] = [20, 16, 18]
        with self.assertRaises(ValueError):
            replay(old, guard, {"a": record})


class VoteTest(unittest.TestCase):
    def test_histogram_equals_pixel_votes(self):
        rng = np.random.default_rng(1)
        masks = rng.random((4, 23, 31)) > 0.5
        truth = rng.random((23, 31)) > 0.3
        hist = np.asarray(histogram(masks, truth))
        for n in range(1, 5):
            self.assertEqual(counts(hist, STARTS, n), score(masks.sum(0) >= n, truth))
        self.assertEqual(
            counts(hist, STARTS[1:], 2), score(masks[1:].sum(0) >= 2, truth)
        )

    def test_prior_enforced(self):
        with self.assertRaises(ValueError):
            evaluate({"a": [[0] * 16] * 2}, {s: {"a": [1, 1, 1]} for s in STARTS[:2]})

    def test_six_starts(self):
        starts = (*STARTS, "17", "23")
        masks = np.arange(64)[None, :] & (1 << np.arange(6)[:, None])
        masks = (masks > 0)[:, None, :]
        truth = masks[3]
        hist = np.asarray(histogram(masks, truth))
        for n in range(1, 7):
            self.assertEqual(
                counts(hist, starts, n, starts), score(masks.sum(0) >= n, truth)
            )
