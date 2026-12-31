import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import outline_utility as utility
from normal_parts.outline_utility_results import audit, decisions


class UtilityTests(unittest.TestCase):
    def test_paired_decision(self):
        scores = np.full((32, 3, 4, 2), 50.0)
        stats = utility.summarize(scores)
        self.assertFalse(utility.accept(stats))
        scores[:, :, 0, 1] += 8
        scores[:, :, 1, 1] -= 4
        stats = utility.summarize(scores)
        self.assertEqual(stats["interval"], [1, 1])
        self.assertEqual(
            decisions(stats, 3), [True, True, True, False, True, True, True, True]
        )
        stats["by_photo"][1] = 20
        with self.assertRaises(ValueError):
            decisions(stats, 3)

    def test_seed_reproduction(self):
        rng = np.random.default_rng(42)
        images = rng.integers(0, 256, (2, 110, 110, 3), dtype="B")
        original = images.copy()
        locations = np.array([[0, 0], [109, 109]])
        hist = np.ones((64, 64, 64), "f")
        a = utility.trial(images, locations, hist, 2, 7)
        b = utility.trial(images, locations, hist, 2, 7)
        self.assertEqual(a.shape, (2, 4, 2))
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(images, original)

    def test_fit_only_positive_gain(self):
        candidates = [({"by_photo": [v]}, 1, 2, 3) for v in [-1, 0, 1]]
        with (
            patch.object(utility, "assess", return_value=candidates),
            patch.object(utility.remaining_regions, "fit", return_value="net") as fit,
        ):
            summaries, models = utility.learn(None)
        fit.assert_called_once_with(1, 2, 3)
        self.assertEqual(len(summaries), 3)
        self.assertEqual(models, ["net"])

    def test_replay_rejects_changed_selection(self):
        stats = utility.summarize(np.full((32, 2, 4, 2), 50.0))
        control = {"p": {"limits": [[1, 1]], "test": {}}}
        records = {"p": {"validation": [stats], "selected": None}}
        self.assertFalse(audit(records, control, {"p": 2})["p"][-1])
        records["p"]["selected"] = control["p"]
        with self.assertRaisesRegex(ValueError, "selection"):
            audit(records, control, {"p": 2})
