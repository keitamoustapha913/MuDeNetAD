import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import shared_part_bend as bend


class BendTests(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((78, 78)) - 38.5
        self.ring = abs(np.hypot(y, x) - 17) < 6
        self.image = np.repeat((200 * self.ring).astype("B")[..., None], 3, axis=2)

    def test_edit_is_repeatable_and_keeps_source(self):
        original = self.image.copy()

        def edit():
            return bend.bend(
                self.image, self.ring.astype("f"), np.random.default_rng(591)
            )

        image, mask = edit()
        self.assertTrue(mask.any())
        self.assertTrue((image[mask] != original[mask]).any())
        np.testing.assert_array_equal(self.image, original)
        for actual, expected in zip((image, mask), edit(), strict=True):
            np.testing.assert_array_equal(actual, expected)

    def test_angular_sampling_wraps_at_right_edge(self):
        sample = bend.ray(np.indices(self.ring.shape)[0])
        self.assertEqual(sample.shape, (128, 32))
        self.assertGreater(sample[1, 20], sample[0, 20])
        self.assertLess(sample[-1, 20], sample[0, 20])
        np.testing.assert_allclose(sample[:, 0], 38.5)

    def test_only_extend_connected_material_after_positive_decision(self):
        initial = np.zeros_like(self.ring)
        initial[30, 30:32] = True
        scores = np.zeros(initial.shape)
        scores[30, 31:35] = 2
        scores[10, 12] = 2
        check = bend.Check(None, None, None, 1)
        with (
            patch.object(bend.loss, "outline", return_value=initial),
            patch.object(bend, "field", return_value=scores),
            patch.object(bend, "predict", side_effect=[[-1], [1]]),
        ):
            gap = check.complete(self.image, None)
            moved = check.complete(self.image, None)
        np.testing.assert_array_equal(gap["joint"], initial)
        np.testing.assert_array_equal(moved["joint"], gap["always"])
        self.assertTrue(moved["joint"][30, 30:35].all())
        self.assertEqual(moved["joint"].sum(), 5)
        self.assertEqual(initial.sum(), 2)

    def test_calibration_needs_overlapping_bends(self):
        with patch.object(bend.loss, "outline", return_value=~self.ring):
            self.assertIsNone(
                bend.calibrate(
                    None,
                    [
                        (True, self.image, self.ring, None),
                        (False, self.image, ~self.ring, None),
                    ],
                )
            )

    def test_disabled_calibration_keeps_warning_and_prior(self):
        check = bend.Check(None, None, None, None)
        with patch.object(bend.loss, "outline", return_value=self.ring):
            for m in check.complete(self.image, None).values():
                np.testing.assert_array_equal(m, self.ring)
        for m in check.options(self.image, self.ring).values():
            np.testing.assert_array_equal(m, self.ring)
