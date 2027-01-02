import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import shared_landmark_filter as study
from tests.test_shared_inner_landmark import item


class FilterTest(unittest.TestCase):
    def test_learned_kernel_is_normalized_and_reproducible(self):
        patches = [study.old.crop(item(), (40, 40))]
        state = torch.get_rng_state()
        w = study.fit_filter(patches, 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(np.all(w >= 0))
        self.assertAlmostEqual(float(w.sum()), 1, places=5)
        np.testing.assert_array_equal(w, study.fit_filter(patches, 42))

    def test_correlation_matches_direct_sum_at_edge(self):
        kernel = np.zeros((3, 21, 21), "f")
        kernel[2, 12, 9] = 0.75
        kernel[1, 10, 10] = 0.25
        c = np.full((80, 80, 3), 120, "B")
        c[13, 39, 2] = 20
        c[3, 3] = 0
        center, value = study.locate(c, kernel)
        np.testing.assert_array_equal(center, [11, 40])
        self.assertAlmostEqual(
            value,
            float((kernel * study.old.crop(c, center).transpose(2, 0, 1)).sum()),
            places=4,
        )

    def test_calibration_includes_validation_and_strict_threshold(self):
        kernel = np.zeros((3, 21, 21), "f")
        kernel[0, 10, 10] = 1
        with patch.object(study, "fit_filter", return_value=kernel):
            alarm = study.Filter.learn(None, [item() + 5], [item()], 7)
        self.assertAlmostEqual(alarm.floor, 10, places=4)
        self.assertEqual(alarm.options(item(), 80), {})

    def test_recentered_and_aligned_outputs_are_independent(self):
        c = item()
        prior = np.zeros((100, 100), bool)
        with patch.object(study.old, "groups", return_value=[(0, [(3, 8, 80, c)])]):
            model = unittest.mock.Mock()
            model.options.return_value = {
                "aligned": np.eye(80, dtype=bool),
                "joint": np.ones((80, 80), bool),
            }
            comparison = study.Comparison(study.old.Check([], {}), {0: model})
            result = comparison.options(None, prior)
        self.assertTrue(result["aligned"][8, 3])
        self.assertEqual(result["aligned"].sum(), 80)
        self.assertEqual(result["joint"].sum(), 6400)
        self.assertFalse(prior.any())
        self.assertFalse(result["fixed"].any())

    def test_inspector_uses_learned_center_and_preserves_prior(self):
        base = unittest.mock.Mock()
        base.predict.return_value = np.zeros((80, 80), bool)
        model = unittest.mock.Mock()
        model.options.return_value = {
            "aligned": np.zeros((80, 80), bool),
            "joint": np.eye(80, dtype=bool),
        }
        inspector = study.Inspector(base, study.old.Check([], {0: model}))
        with patch.object(
            study.old, "groups", return_value=[(0, [(0, 0, 80, item())])]
        ):
            self.assertEqual(inspector.predict(None).sum(), 80)
            base.predict.return_value[1, 2] = True
            self.assertIs(inspector.predict(None), base.predict.return_value)
            model.options.assert_called_once()
