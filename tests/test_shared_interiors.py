import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts import shared_interiors as detector


class InteriorTests(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((128, 160))
        self.left = (x > 10) & (x < 65) & (y > 20) & (y < 100)
        self.right = (x > 70) & (x < 125) & (y > 20) & (y < 100)
        self.im = np.full((256, 320, 3), 120, np.uint8)

    def test_outer_context_does_not_start_alarm(self):
        z = np.zeros(self.left.shape)
        z[36, 10] = 2
        z[36, 11:16] = 0.65
        self.assertFalse(detector.components(z, self.left).any())
        z[36, 15] = 1.06
        z[37, 50] = 0.9
        mask = detector.components(z, self.left)
        self.assertTrue(mask[36, 10])
        self.assertFalse(mask[37, 50])

    def test_each_context_cell_has_at_most_one_owner(self):
        a, b = detector.territories([self.left, self.right])
        self.assertFalse((a & b).any())
        self.assertTrue(a[50, 65] and b[50, 70])
        self.assertFalse(a[10, 50] or b[10, 50])

    def test_uniform_reference(self):
        self.assertIsNone(detector.Interiors.learn(None, [], [], []))
        model = Mock(masks=[self.left, self.right])
        m = detector.Interiors.learn(model, [], [self.im], [self.im])
        self.assertTrue(np.all(m.scale > 0))
        prior = np.zeros(self.im.shape[:2], bool)
        self.assertFalse(m.options(self.im, prior)["complete"].any())

    @patch.object(detector, "score")
    def test_concentrated_evidence_refines_broad_warning(self, score):
        z = np.zeros(self.left.shape)
        z[35:48, 35:48] = 2
        score.return_value = z
        model = detector.Interiors(
            [self.left], [], [], [], np.ones_like(z), [0.2], [1.0]
        )
        prior = self.left.repeat(2, 0).repeat(2, 1)
        result = model.options(self.im, prior)
        self.assertTrue(result["core"][60, 60])
        self.assertFalse(result["complete"][60, 60])
        self.assertTrue(result["complete"][80, 80])
        self.assertTrue(prior[60, 60])

    @patch.object(detector.portions, "peaks")
    def test_residual_requires_expected_count(self, peaks):
        part = Mock(region=self.left, zone=self.left, count=2, radius=10)
        peaks.return_value = [(10, 40, 35)]
        field = self.left.astype("f")
        self.assertFalse(detector.residual(part, field).any())
        peaks.return_value.append((10, 80, 35))
        r = detector.residual(part, field)
        self.assertTrue(r[60, 35])
        self.assertFalse(r[40, 35] or r[80, 35])

    def test_fallback(self):
        base = Mock()
        self.assertIs(
            detector.Inspector(base, None).predict(self.im), base.predict.return_value
        )

    @patch.object(detector, "score")
    def test_long_interface_cannot_replace_region(self, score):
        z = np.zeros(self.left.shape)
        z[35:38, 15:55] = 2.0
        score.return_value = z
        model = detector.Interiors(
            [self.left], [], [], [], np.ones_like(z), [0.2], [1.0]
        )
        prior = self.left.repeat(2, 0).repeat(2, 1)
        result = model.options(self.im, prior)
        np.testing.assert_array_equal(result["complete"], prior)

    @patch.object(detector.portions, "field")
    @patch.object(detector, "score")
    def test_keep_existing_vacancy(self, score, field):
        z = np.zeros(self.left.shape)
        z[35:48, 35:48] = 2
        score.return_value = z
        field.return_value = np.zeros_like(z, dtype="f")
        part = Mock(region=self.left, zone=self.left, count=2, radius=10, low=0.5)
        model = detector.Interiors(
            [self.left], [part], [], [], np.ones_like(z), [0.2], [1.0]
        )
        prior = self.left.repeat(2, 0).repeat(2, 1)
        np.testing.assert_array_equal(model.options(self.im, prior)["complete"], prior)
