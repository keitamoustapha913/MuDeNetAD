import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_color_prediction as prediction
from normal_parts import site_color_prediction_check as check


class TestColorPrediction(unittest.TestCase):
    def test_all_networks_must_agree_at_same_patch(self):
        rows = np.zeros((2, 18), "f")
        group = [
            (lambda x: np.array([4.0, 1.0]), 2.0),
            (lambda x: np.array([1.0, 4.0]), 2.0),
            (lambda x: np.array([2.0, 6.0]), 1.0),
        ]
        with patch.object(prediction.pairs, "distance", return_value=np.ones(2)):
            single, all_three = prediction.scores((None, {42: group}), 42, rows)
        np.testing.assert_array_equal(single, [2.0, 0.5])
        np.testing.assert_array_equal(all_three, [0.5, 0.5])

    def test_each_start_uses_both_healthy_splits(self):
        rows = np.zeros((3, 18), "f")
        bank = (None, rows, rows[:2], np.array([1.0, 3.0, 1.0]), np.array([1.0, 4.0]))

        def fake_fit(train, seed):
            self.assertIs(train, rows)
            return lambda x: np.full(len(x), seed)

        with patch.object(prediction, "fit", side_effect=fake_fit):
            _, models = prediction.learn(bank, (7,))
        self.assertEqual([limit for _, limit in models[7]], [28, 32, 36])

    def test_reproducibility_and_finite_uncertainty(self):
        rng = np.random.default_rng(42)
        rows = rng.normal(size=(64, 18)).astype("f")
        rows[:, 4:7] = rows[:, 7:10]
        state = torch.get_rng_state()
        a, b = [prediction.fit(rows, 42, steps=4)(rows) for _ in range(2)]
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        np.testing.assert_array_equal(a, b)
        self.assertTrue(np.isfinite(a).all())

    def test_ignore_prior_alarm_and_require_strict_exceedance(self):
        prior = np.eye(2, dtype=bool)
        self.assertTrue(
            all(x is prior for x in prediction.options(None, 7, None, prior))
        )
        empty = np.zeros_like(prior)
        with (
            patch.object(
                prediction.pairs, "candidates", return_value=np.zeros((1, 18))
            ),
            patch.object(prediction, "scores", return_value=[np.ones(1)] * 2),
        ):
            self.assertTrue(
                all(x is empty for x in prediction.options(None, 7, None, empty))
            )

    def test_mark_is_repeatable_and_confined_to_mask(self):
        image = np.zeros((100, 160, 3), "B")
        a, m = check.tint(image, np.random.default_rng(59))
        b, n = check.tint(image, np.random.default_rng(59))
        self.assertFalse(image.any())
        self.assertTrue(m.any())
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(m, n)
        np.testing.assert_array_equal(a.any(2), m.astype(bool))
