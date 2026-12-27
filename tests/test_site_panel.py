import unittest

import numpy as np

from normal_parts.site_panel import Panel, discover_groups, project
from normal_parts.site_panel_results import replay


class TestPanel(unittest.TestCase):
    def setUp(self):
        self.centers = np.array([[20, 25, 10, 8], [60, 25, 8, 16]])
        self.minimum = self.centers[:, 2:] - 1
        self.limit = np.full((2, 2), 4)
        self.offset = np.array([2, 0])

    def draw(self, *items):
        observations = [
            (i, r, r[:2] - self.centers[i, :2] - self.offset) for i, r in items
        ]
        return project(
            observations,
            self.centers,
            self.limit,
            self.minimum,
            np.ones((2, 2)),
            self.offset,
            (50, 80),
        )

    def test_alignment_and_recurring_locations(self):
        offsets = np.array([[i * 8, 0] for i in range(10)])
        rows = [self.centers + np.r_[o, [0, 0]] for o in offsets]
        groups = discover_groups(rows, offsets)
        self.assertEqual(len(groups), 2)
        for group, ids in groups:
            self.assertEqual(len(ids), 10)
            self.assertTrue((group == group[0]).all())

    def test_duplicate_contours_cannot_fake_recurrence(self):
        self.assertFalse(
            discover_groups([[self.centers[0]] * 10] + [[]] * 9, np.zeros((10, 2)))
        )

    def test_normal_motion_is_allowed(self):
        self.assertFalse(self.draw((0, np.array([26, 25, 10, 8]))).any())

    def test_displacement_covers_both_areas_without_filling_gap(self):
        m = self.draw((0, np.array([42, 25, 10, 8])))
        self.assertTrue(m[25, 22] and m[25, 42])
        self.assertFalse(m[25, 32])

    def test_small_fragment_requires_compatible_exchange(self):
        a = (0, np.array([62, 25, 8, 7]))
        self.assertFalse(self.draw(a).any())
        b = (1, np.array([22, 25, 8, 16]))
        self.assertTrue(self.draw(a, b)[31, 62])

    def test_ambiguous_identity_abstains(self):
        self.assertFalse(
            self.draw(
                (0, np.array([22, 25, 10, 8])), (0, np.array([40, 25, 10, 8]))
            ).any()
        )

    def test_no_rectangles(self):
        blank = np.zeros((10, 48, 48, 3), "uint8")
        self.assertIsNone(Panel.learn(blank, blank))

    def test_overlap_between_normal_ranges_prevents_revision(self):
        old = {"a": [4, 0, 1]}
        record = [self.centers, {"42": {"95": {"a": [4, 3, 3]}}}]
        self.assertIs(replay(old, record, "42", "95", {"42": [[20, 5], [20, 5]]}), old)
        self.assertEqual(
            replay(old, record, "42", "95", {"42": [[19, 5], [20, 5]]})["a"], [4, 3, 3]
        )

    def test_padding_cannot_select_new_photos(self):
        record = [self.centers, {"42": {"95": {}, "tight": {"a": [2, 1, 1]}}}]
        with self.assertRaises(ValueError):
            replay({}, record, "42", "tight")
