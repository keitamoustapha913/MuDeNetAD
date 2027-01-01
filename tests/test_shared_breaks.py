import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import shared_breaks as link


def straight():
    return link.Path(
        np.full(110, 10),
        np.zeros(110),
        np.array([60.0, 60.0]),
        np.array([1.0, 0.0]),
        np.array([0.0, 1.0]),
        np.arange(-55, 55),
    )


class BreakTests(unittest.TestCase):
    def test_gap_interpolates_between_visible_segments(self):
        image = np.zeros((120, 220, 3), "B")
        image[55:65, 20:200, 2] = 200
        image[:, 90:117] = 0
        with patch.object(
            link.tube,
            "observe",
            return_value=(None, None, np.array([[20.0, 60.0], [200.0, 60.0]])),
        ):
            r = link.extract(image, type("Model", (), {"pair": None})())
        self.assertEqual(r.width.min(), 0)
        self.assertEqual(r.width.max(), 10)
        np.testing.assert_allclose(r.center, -0.5)

    def test_features_separate_bends_from_width(self):
        r = straight()
        r.center[55:] += 4
        x = link.features(r, 10)
        self.assertEqual(x[0].max(), 0)
        self.assertAlmostEqual(x[1].max(), 0.4)

    def test_rotated_gap(self):
        r = straight()
        z = np.full(110, -1.0)
        z[42:60] = 2
        mask = link.render((120, 120), r, z, 1, 10)
        r.axis, r.normal = r.normal, r.axis
        np.testing.assert_array_equal(mask.T, link.render((120, 120), r, z, 1, 10))
        self.assertTrue(mask[60, 60])

    def test_disconnected_low_scores_do_not_extend_alarm(self):
        z = np.full(110, -1.0)
        z[20:30] = 2
        z[75:90] = 0.9
        mask = link.render((120, 120), straight(), z, 1, 10)
        self.assertFalse(mask[:, 70:].any())
        self.assertTrue(mask[:, 30].any())

    def test_no_training_without_conduit(self):
        self.assertIsNone(link.Breaks.learn(None, [], [], 42))

    def test_preserve_existing_warning(self):
        prior = np.eye(10, dtype=bool)
        model = link.Breaks(None, 10, None, None, {}, 0)
        self.assertIs(model.options(None, prior)["complete"], prior)

    def test_training_repeats(self):
        a = link.train([straight()], 10, 42)
        b = link.train([straight()], 10, 42)
        for x, y in zip(a.parameters(), b.parameters(), strict=True):
            self.assertTrue(torch.equal(x, y))
