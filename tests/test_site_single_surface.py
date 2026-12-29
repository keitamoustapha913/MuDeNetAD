import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts import site_single_surface as single


class SingleSurfaceTests(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[:49, :106]
        self.axis = np.stack([2 * x, y], 2)
        self.span = SimpleNamespace(limits=(np.array([57, 85]), 7, 0))
        self.photo = np.zeros((80, 240, 3), "B")

    def test_independent_view_keeps_recognized_part_only(self):
        record = None, np.array([59, 14]), [self.axis, self.axis]
        self.assertEqual(single.pitch.patches(self.photo, record, self.span), [])
        crops = single.pitch.patches(self.photo, record, self.span, independent=True)
        self.assertEqual(len(crops), 1)
        self.assertEqual(crops[0][0].shape, (43, 89, 3))

    def test_invalid_length_abstains(self):
        record = None, np.array([12, 99]), [self.axis, self.axis]
        self.assertFalse(
            single.pitch.patches(self.photo, record, self.span, independent=True)
        )

    def test_distances_must_agree_spatially(self):
        a = np.zeros((4, 4, 2), "f")
        a[:2, :, 0] = 1
        a[2:, :, 1] = 10
        self.assertEqual(single.strength(a), 0)
        a[:2, :, 1] = 10
        self.assertEqual(single.strength(a), 5)
        self.assertTrue(np.isfinite(single.inputs(a)).all())

    def test_strict_calibration_and_strongest_view(self):
        model = SimpleNamespace(span=self.span)
        fields = [np.full((2, 2, 2), x, "f") for x in [2, 3, 1]]
        with (
            patch.object(
                single, "views", return_value=[(None, i, None) for i in range(3)]
            ),
            patch.object(single, "fields", side_effect=fields * 2),
            patch.object(
                single, "outlines", side_effect=lambda shape, f, c, g, net: {"view": c}
            ),
        ):
            self.assertFalse(single.predict(model, (None, 9, None), self.photo))
            self.assertEqual(
                single.predict(model, (None, 4, None), self.photo), {"view": 1}
            )

    def test_no_model_preserves_counts(self):
        prior = [(True, False, 4, 0, 0)]
        result = single.extend(None, {42: {"joined_extent": prior}}, {})
        self.assertEqual(result[42], dict.fromkeys(single.METHODS, prior))
