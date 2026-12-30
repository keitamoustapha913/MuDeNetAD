import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import site_chroma_outline as review


class ChromaOutlineTests(unittest.TestCase):
    def test_simulation_is_seeded_and_preserves_bank(self):
        bank = np.zeros((2, 120, 110, 2), "f")
        x, y = review.simulate(bank, np.random.default_rng(42))
        self.assertEqual(x.shape, (256, 18))
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(set(y), {0, 1})
        self.assertFalse(bank.any())
        for a, b in zip(
            (x, y), review.simulate(bank, np.random.default_rng(42)), strict=True
        ):
            np.testing.assert_array_equal(a, b)

    def test_features_do_not_depend_on_color_axis_sign(self):
        field = np.random.default_rng(3).normal(size=(43, 42, 2)).astype("f")
        mask = np.zeros((43, 42), bool)
        mask[:20, 10:22] = True
        field[mask] += 10
        np.testing.assert_allclose(
            review.features(mask, field), review.features(mask, -field)
        )

    def test_cutoffs_preserve_connected_support_and_exclude_remotely_similar_region(
        self,
    ):
        mask = np.zeros((90, 90), bool)
        mask[:5, :5] = True
        p = np.zeros((40, 40), "f")
        p[:8, :8] = 0.4
        p[20:35, 20:35] = 0.9
        with patch.object(review, "probability", return_value=p):
            strict, loose = review.predict(mask, np.zeros((90, 90, 2)), None)
        self.assertIsNone(strict)
        self.assertEqual(loose.shape, mask.shape)
        self.assertTrue(loose[6, 6])
        self.assertFalse(loose[25, 25])

    def test_no_candidate_skips_training(self):
        self.assertEqual(list(review.inspect(None, [], [], {}, 42)), [])
        mask = np.zeros((20, 20), bool)
        self.assertEqual(review.predict(mask, None, None), (None, None))
        self.assertEqual(
            list(review.inspect(None, [None], [2], {0: (mask, None)}, 42)), []
        )
