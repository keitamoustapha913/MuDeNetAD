import unittest

import numpy as np

from normal_parts import site_item_injury as injury


class ItemInjuryTest(unittest.TestCase):
    def test_artificial_damage_is_repeatable_and_keeps_source(self):
        image = np.full((96, 96, 3), 130, "B")
        first = injury.injury(image, np.random.default_rng(42))
        second = injury.injury(image, np.random.default_rng(42))
        for a, b in zip(first, second, strict=True):
            np.testing.assert_array_equal(a, b)
        self.assertTrue((image == 130).all())
        self.assertTrue(first[1].any())
        self.assertTrue((first[0][first[1] > 0] != 130).any())

    def test_peak_ignores_border_and_compares_objects(self):
        fields = np.zeros((3, 48, 48), "f")
        fields[0, :3, :3] = 20
        fields[1, 22:25, 22:25] = 5
        fields[2, 14:17, 14:17] = 3
        score, index = injury.strongest(fields)
        self.assertEqual(score, 5)
        self.assertEqual(index, (1, 23, 23))

    def test_reprojection_does_not_wrap(self):
        patch = np.ones((48, 48), bool)
        mask = injury.project(patch, np.array([2.0, 3.0, 1.0]), 12, (40, 50))
        self.assertTrue(mask[3, 2])
        self.assertFalse(mask[-1].any() or mask[:, -1].any())

    def test_texture_rejects_smooth_alarm_and_prior_is_preserved(self):
        from unittest.mock import patch

        im = np.zeros((96, 96, 3), "B")
        scores = np.full((1, 48, 48), -5, "f")
        scores[0, 21:26, 21:26] = 4
        sample = (im, np.array([[48.0, 48.0]]), scores)
        rows = [
            (True, False, 0, 0, 0),
            (False, False, 1, 1, 1),
            (False, False, 0, 1, 0),
        ]
        truth = np.zeros((96, 96), bool)
        truth[48, 48] = True
        with patch.object(
            injury,
            "evidence",
            side_effect=[(1, 10, None), (3, 5, (0, 23, 23)), (3, 12, (0, 23, 23))],
        ):
            out = injury.review(
                [sample],
                [sample] * 3,
                rows,
                48,
                lambda i: truth if i else np.zeros_like(truth),
            )
        self.assertGreater(out["centered_peak"][0][2], 0)
        self.assertEqual(out["item_injury"][:2], rows[:2])
        self.assertEqual(out["item_injury"][2][-1], 1)

    def test_no_assortment_does_not_read_images(self):
        rows = [(True, False, 0, 0, 0)]
        out = injury.extend(None, {42: {"item_surface": rows}}, {})
        for key in injury.METHODS:
            self.assertEqual(out[42][key], rows)
