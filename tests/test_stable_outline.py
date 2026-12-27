import unittest

import numpy as np

from normal_parts.stable_outline import (
    StableOutline,
    choose,
    eligible,
    interior,
    interior_gaps,
    local_gaps,
    neighborhood,
    stability,
)
from normal_parts.stable_outline_results import compare


class TestStableOutline(unittest.TestCase):
    def test_silhouette_recurrence(self):
        images = np.zeros((21, 80, 80, 3), np.uint8)
        images[:, 10:70, 10:40] = 200
        self.assertTrue(eligible(*stability(images)))
        images[10] = images[10, :, ::-1].copy()
        self.assertFalse(eligible(*stability(images)))
        self.assertIsNone(StableOutline.learn(images, images, 42))

    def test_blank(self):
        blank = np.zeros((12, 80, 80, 3), np.uint8)
        self.assertFalse(eligible(*stability(blank)))

    def test_limits_are_local(self):
        peak = np.zeros((50, 50), "f")
        peak[10, 20] = 50
        limits = neighborhood(peak, 50)
        self.assertEqual(limits[14, 21], 50)
        self.assertEqual(limits[16, 21], 5)

    def test_connected_component_uses_strictest_limit(self):
        labels = np.array([[0, 1, 1], [0, 2, 2]], "i")
        scores = np.array([0, 5, 6])
        limits = np.array([[0, 1, 5], [0, 5, 5]])
        np.testing.assert_array_equal(local_gaps(labels, scores, limits), labels == 2)

    def test_exclude_whole_gap_at_variable_edge(self):
        prior = np.ones((50, 50), "f")
        prior[:, :5] = 0
        core = interior(prior, prior.shape)
        labels = np.zeros_like(core, "i")
        labels[10, 5:25] = 1
        labels[15, 20:30] = 2
        labels[25, 20:30] = 3
        mask = interior_gaps(labels, np.array([0, 5, 5, 0.9]), core)
        np.testing.assert_array_equal(mask, labels == 2)

    def test_weak_interior_never_displaces_prior(self):
        self.assertEqual(choose({"small": 90}, 0), "small")
        self.assertIsNone(choose({"small": 90}, 30))

    def test_only_replace_strong_solid_conflicts(self):
        sizes = {"local": 100, "wide": 190, "rough": 220, "global": 100}
        for prior in (0, 10, 700):
            self.assertEqual(choose(sizes, prior), "rough")
        self.assertIsNone(choose(sizes, 100))
        self.assertIsNone(choose(dict(sizes, wide=250), 1000))
        self.assertIsNone(choose({**sizes, "global": 0}, 1000))

    def test_replay_checks_eligibility(self):
        data = {"a": {"stability": [0.45, 0.99], "report": None}}
        with self.assertRaises(ValueError):
            compare({"a": {}}, data, "replace")
        with self.assertRaises(ValueError):
            compare({"a": {}}, {}, "replace")

    def test_no_selection_by_overlap(self):
        rows = {"a": {"x": [8, 0, 0]}}
        opts = {"rough": [1, 4], "wide": [8, 9], "local": [4, 5]}
        data = {
            "a": {"stability": [0.45, 0.99], "report": {"images": {"x": [8, opts]}}}
        }
        self.assertEqual(compare(rows, data, "replace")["a"]["x"], [8, 1, 4])
        self.assertEqual(rows["a"]["x"], [8, 0, 0])
