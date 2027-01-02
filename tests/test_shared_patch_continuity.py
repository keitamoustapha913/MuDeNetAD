import unittest

import numpy as np

from normal_parts import shared_patch_continuity as continuity


class ContinuityTests(unittest.TestCase):
    def setUp(self):
        self.trace = np.repeat(np.array([[5.0], [2.0], [1.0]]), 60, axis=1)

    def test_interpolation_follows_both_sides_of_gap(self):
        self.trace[1] = np.arange(60)
        self.trace[:, 20:30] = 0
        x, center = continuity.features(self.trace, 5)
        np.testing.assert_allclose(center, np.arange(60))
        np.testing.assert_array_equal(x[20:30, 0], 0)

    def test_no_visible_link_has_finite_features(self):
        x, center = continuity.features(self.trace * 0, 5)
        self.assertTrue(np.isfinite(x).all())
        self.assertFalse(center.any())

    def test_synthetic_gap_labels_only_erased_sections(self):
        edited, y = continuity.synthetic(
            self.trace, 5, np.random.default_rng(42), False
        )
        np.testing.assert_array_equal(edited[0] == 0, y.astype(bool))
        self.assertTrue((self.trace[0] == 5).all())

    def test_shift_supervises_transition_preserving_mass(self):
        edited, y = continuity.synthetic(self.trace, 5, np.random.default_rng(42), True)
        np.testing.assert_array_equal(edited[0], self.trace[0])
        change = np.flatnonzero(np.diff(edited[1]))
        np.testing.assert_array_equal(np.flatnonzero(y), [change[0], change[0] + 1])

    def test_outlines_exclude_outside_pixels(self):
        active = np.array([True, False, True])
        index = np.arange(-1, 4)
        mask = continuity.outline(active, index, np.zeros(5), np.zeros(3), 1)
        np.testing.assert_array_equal(mask, [False, True, False, True, False])

    def test_short_gap_rejected_without_using_product_name(self):
        im = np.zeros((24, 36, 3), "B")
        mask = np.zeros(im.shape[:2], bool)
        mask[6:16, 6:14] = True
        row = continuity.relation.body.bodies(mask | np.roll(mask, 12, axis=1), 5)
        self.assertIsNone(continuity.profile(im, row, 50))

    def test_isolated_color_match_does_not_move_center(self):
        ids = np.repeat([0, 2, 3], 5)
        v = np.tile([0, 1, 2, 3, 100], 3)
        keep = continuity.consensus(ids, v, 4)
        np.testing.assert_array_equal(keep, v < 100)
        self.assertEqual(len(continuity.consensus(ids[:0], v[:0], 5)), 0)

    def test_support_never_wraps_around_the_ends(self):
        active = np.array([True, False, True, True, False, True])
        np.testing.assert_array_equal(
            continuity.adjacent(active), [False, False, True, True, False, False]
        )

    def test_synthetic_overlap_increases_width_only_in_target(self):
        edited, y = continuity.synthetic(self.trace, 5, np.random.default_rng(42), 2)
        np.testing.assert_array_equal(edited[0] > self.trace[0], y.astype(bool))
        np.testing.assert_array_equal(self.trace[1], edited[1])
