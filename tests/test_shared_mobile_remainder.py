import unittest

import numpy as np

from normal_parts.shared_mobile_remainder import Remainder, optimize, profiles
from normal_parts.shared_mobile_templates import Space


class RemainderTests(unittest.TestCase):
    def setUp(self):
        shape = (40, 40)
        self.space = Space(np.zeros(shape, "f"), np.ones(shape, bool), 0, 3)
        self.bank = np.zeros((6, 12, 256))
        self.bank[:, 0, 5] = [40, 60, 40, 60, 40, 60]
        self.bank[:, 1, 5] = [60, 40, 60, 40, 60, 40]
        self.bank[:, 1, 6] = [30, 60, 30, 60, 30, 60]

    def test_suppresses_known_centers_only(self):
        image = np.zeros((40, 40), "B")
        image[10, 10] = image[28, 28] = 255
        row = np.array([[10, 10, 0.5], [28, 28, -1]])
        profile = profiles(image, row, self.space)
        self.assertEqual(profile[2, 255], 1)
        self.assertTrue((np.diff(profile, axis=1) <= 0).all())

    def test_mixture_learns_cancellation(self):
        z = np.array([[0.5, 1.5, 1.5], [1.5, 0.5, 0.5]])
        weights = optimize(z)
        self.assertTrue((weights > 0).all())
        self.assertAlmostEqual(float(weights.sum()), 1, places=6)
        self.assertLess((z @ weights).std(), 0.001)

    def test_validation_changes_only_the_limit(self):
        lo = self.bank[:1] * 0.2
        a = Remainder.fit(self.space, 2, self.bank, self.bank[:1])
        b = Remainder.fit(self.space, 2, self.bank, lo)
        np.testing.assert_array_equal(a.weights, b.weights)
        np.testing.assert_array_equal(a.means, b.means)
        self.assertGreater(a.minimum, b.minimum)
        self.assertEqual(b.minimum, b.scores(lo)[0])

    def test_no_stable_size_candidates(self):
        self.assertIsNone(Remainder.fit(self.space, 2, self.bank * 0, self.bank))

    def test_controls_share_candidates(self):
        a, b = [
            Remainder.fit(self.space, 2, self.bank, self.bank, mode)
            for mode in ("single", "equal")
        ]
        np.testing.assert_array_equal(a.indices, b.indices)
        self.assertEqual(np.count_nonzero(a.weights), 1)
        self.assertEqual(np.count_nonzero(b.weights), 3)

    def test_single_image_and_batch_agree(self):
        image = np.zeros((40, 40), "B")
        image[16:24, 16:24] = 140
        points = np.array([[4, 4, 0.9], [20, 20, 0.4]])
        bank = np.stack([profiles(image, points[:1], self.space)] * 4)
        model = Remainder.fit(self.space, 1, bank, bank)
        self.assertFalse(model.missing(image, points))
        self.assertTrue(model.missing(image * 0, points))
