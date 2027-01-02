import unittest

import numpy as np

from normal_parts import shared_surface_shapes as shapes


class SurfaceShapesTest(unittest.TestCase):
    def setUp(self):
        self.image = np.random.default_rng(42).integers(
            256, size=(80, 80, 3), dtype="B"
        )

    def test_examples_are_repeatable_local_edits(self):
        original = self.image.copy()
        for mode in ("slit", "edge", "flat"):
            fn = shapes.simulator(mode)
            im, target = fn(self.image, np.random.default_rng(7), mode)
            again, truth = fn(self.image, np.random.default_rng(7), mode)
            np.testing.assert_array_equal(im, again)
            np.testing.assert_array_equal(target, truth)
            self.assertTrue(0 < target.sum() < target.size / 2)
            self.assertTrue(np.any(im[target > 0] != original[target > 0]))
            np.testing.assert_array_equal(original, self.image)

    def test_rim_changes_appearance_at_same_location(self):
        a, y = shapes.cavity(self.image, np.random.default_rng(3), "edge")
        b, z = shapes.cavity(self.image, np.random.default_rng(3), "flat")
        np.testing.assert_array_equal(y, z)
        self.assertFalse(np.array_equal(a, b))

    def test_both_checks_use_healthy_maxima(self):
        z = np.zeros((40, 40), "f")
        z[19:24, 18:22] = 1
        limit = shapes.limits([self.image], [z])
        obj = shapes.ShapeReview([], None, {0: limit})
        ((_, flags),) = obj.decisions(0, self.image, z)
        self.assertEqual(flags, (True, False, False))
        ((_, flags),) = obj.decisions(0, self.image, z * 2)
        self.assertEqual(flags, (True, True, True))

    def test_support_follows_connected_weak_pixels_only(self):
        z = np.full((10, 10), -5.0)
        z[3:7, 3:7] = -1
        z[0, 0] = 1
        seeds = np.zeros_like(z, bool)
        seeds[4, 4] = True
        self.assertEqual(shapes.extend(z, seeds, 2).sum(), 16)
        np.testing.assert_array_equal(shapes.extend(z, seeds, np.inf), seeds)

    def test_one_textured_mark_needs_a_second_on_same_item(self):
        z = np.full((40, 40), -3.0, "f")
        z[16:19, 16:19] = 1
        obj = shapes.SplitReview([], None, {0: np.array([2, 0, 0])})
        ((_, flags),) = obj.decisions(0, self.image, z)
        self.assertEqual(flags, (True, False, False, False))
        z[22:25, 22:25] = 1
        first, second = obj.decisions(0, self.image, z)
        self.assertEqual(first[1], (True, True, False, False))
        self.assertEqual(second[1], (False, False, True, True))
        self.assertEqual(second[0].sum(), 18)

    def test_one_strong_split_does_not_need_a_pair(self):
        z = np.full((40, 40), -3.0, "f")
        z[16:19, 16:19] = 2
        obj = shapes.SplitReview([], None, {0: np.array([1, 0, np.inf])})
        ((_, flags),) = obj.decisions(0, self.image, z)
        self.assertEqual(flags, (False, False, False, True))

    def test_previous_alarm_and_ineligible_photos_are_preserved(self):
        from unittest.mock import Mock

        base = Mock()
        review = Mock()
        for value, check in [(True, review), (False, None)]:
            prior = np.full((8, 8), value)
            base.predict.return_value = prior
            self.assertIs(shapes.Inspector(base, check).predict(None), prior)
        review.options.assert_not_called()

    def test_healthy_training_remainder_reaches_both_stages(self):
        from unittest.mock import patch

        with (
            patch.object(shapes.Previous, "learn") as base,
            patch.object(shapes.SplitReview, "fit") as fit,
        ):
            shapes.Inspector.learn([], list(range(98)), [100], 7, extra=iter([98, 99]))
            self.assertEqual(base.call_args.kwargs["extra"], [98, 99])
            self.assertEqual(list(fit.call_args.args[3]), [96, 97, 98, 99])
