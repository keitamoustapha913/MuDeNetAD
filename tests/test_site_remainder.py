import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.site_remainder import Remainder, residual


class RemainderTests(unittest.TestCase):
    def setUp(self):
        self.im = np.zeros((60, 60, 3), "B")
        self.im[20:40, 20:40] = 100
        self.empty = np.zeros(self.im.shape[:2], bool)
        self.atlas = SimpleNamespace(
            size=(2,), color=np.array([0.01, 0, 0]), foreground=lambda im: self.empty
        )
        self.model = Remainder(
            SimpleNamespace(model=SimpleNamespace(atlas=self.atlas)),
            None,
            (100, None, 0.6, 0.8),
            self.empty.astype("B"),
            np.zeros(32768, bool),
            0,
            0,
        )

    def test_requires_stationary_evidence(self):
        self.assertIsNone(Remainder.learn(None, None, [self.im], [self.im]))

    def test_preserve_directional_warning(self):
        prior = self.im[:, :, 0] > 0
        for mask in self.model.options(self.im, prior, self.empty):
            np.testing.assert_array_equal(mask, prior)

    def test_calibration_suppresses_familiar_residue(self):
        masks = self.model.options(self.im, self.empty, self.empty)
        self.assertTrue(masks[-1][30, 30])
        self.assertFalse(masks[-2].any())
        self.model.limit = 400
        self.assertFalse(self.model.options(self.im, self.empty, self.empty)[-1].any())

    def test_ignore_known_material_and_stable_dividers(self):
        for ref, fg in [
            (self.im[:, :, 0], self.empty),
            (self.model.ref, self.im[:, :, 0] > 0),
        ]:
            self.atlas.foreground = lambda im, fg=fg: fg
            scores, _ = residual(self.im, ref, self.atlas, 100)
            self.assertEqual(scores.max(), 0)
