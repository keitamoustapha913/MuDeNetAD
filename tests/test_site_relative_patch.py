import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_relative_patch as rp


class RelativePatchTests(unittest.TestCase):
    def setUp(self):
        self.im = np.zeros((16, 16, 3), "B")
        crowd = SimpleNamespace(part=np.ones((16, 16), bool), radius=4, limit=0)
        self.mix = SimpleNamespace(
            crowd=crowd,
            layouts=np.zeros((4, 2, 2)),
            center=0,
            scale=1,
            net=None,
            expected=1,
            healthy=0.4,
        )
        self.row = np.array([[2, 2, 1], [10, 10, 1], [5, 5, -1]])

    def test_patch_distance_is_relative_to_nearest_component(self):
        x = rp.matrix([self.im], [self.row[:2]], self.mix.crowd)
        self.assertEqual(x.shape, (1, 16, 15))
        self.assertEqual(x[0, 0, -1], 0)
        self.assertEqual(x[0, 1, -1], 1)
        self.assertEqual(x[0, 10, -1], 0)
        np.testing.assert_array_equal(
            x, rp.matrix([self.im], [self.row[1::-1]], self.mix.crowd)
        )

    def test_protect_partial_outline_and_abnormal_count(self):
        self.assertTrue(rp.eligible(self.mix, self.im, self.row, 0))
        self.assertFalse(rp.eligible(self.mix, self.im, self.row, 1))
        self.assertFalse(rp.eligible(self.mix, self.im, self.row[:1], 0))

    def test_preserve_abnormal_mix(self):
        with (
            patch.object(rp, "interiorvec", return_value=np.zeros(2)),
            patch.object(rp, "deviation", side_effect=[0.5, 0.1]),
        ):
            self.assertFalse(rp.eligible(self.mix, self.im, self.row, 256))
            self.assertTrue(rp.eligible(self.mix, self.im, self.row, 256))

    def test_strict_limit(self):
        x = np.eye(4, dtype="f")
        self.assertIsNone(rp.outline(x, 1, (4, 4)))
        np.testing.assert_array_equal(rp.outline(x, 0.9, (4, 4)), x.astype(bool))

    def test_no_model_carries_forward_all_comparisons(self):
        rows = [(True, False, 0, 0, 0)]
        result = rp.extend(None, {42: {"overlap": rows}}, {})
        self.assertEqual(result[42], dict.fromkeys(rp.METHODS, rows))

    def test_seeded_training_and_finite_constant_features(self):
        x = np.random.default_rng(42).normal(size=(80, 15)).astype("f")
        x[:, 2] = 0
        state = torch.get_rng_state()
        values = rp.responses(x, 42)(x[:5])
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(np.isfinite(values).all())
        np.testing.assert_allclose(values, rp.responses(x, 42)(x[:5]))
