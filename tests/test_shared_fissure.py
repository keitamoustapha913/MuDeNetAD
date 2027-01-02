import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import shared_fissure as study


class FissureTest(unittest.TestCase):
    def test_artificial_cut(self):
        image = np.full((80, 80, 3), 128, "B")
        edited, mask = study.slit(image, None, np.random.default_rng(42))
        replay, same = study.slit(image, None, np.random.default_rng(42))
        np.testing.assert_array_equal(replay, edited)
        np.testing.assert_array_equal(same, mask)
        self.assertEqual(mask.dtype, bool)
        self.assertTrue((edited[mask] != 128).any())
        self.assertTrue((image == 128).all())
        self.assertTrue((edited[~mask] == 128).all(axis=1).any())

    def test_healthy_limits_include_validation_but_mean_uses_training(self):
        train = {0: np.array([[[1, 4]], [[3, 6]]]), 1: np.array([[[7, 7]]])}
        valid = {0: np.array([[[8, 5]]])}
        cal = study.Calibration.learn(train, valid)
        np.testing.assert_array_equal(cal.mean[0], [[2, 5]])
        self.assertEqual(cal.peak, 8)
        self.assertEqual(cal.residual[0], 6)
        self.assertFalse(cal.triggers(0, valid[0][0])["joint"].any())
        self.assertTrue(cal.triggers(1, np.array([[8, 8]]))["local"].all())
        self.assertFalse(cal.triggers(1, np.array([[8, 8]]))["joint"].any())

    def test_both_checks_must_agree_at_same_pixel(self):
        cal = study.Calibration.learn({0: np.array([[[0, 10]], [[4, 14]]])}, {})
        signals = cal.triggers(0, np.array([[6, 14.0]]))
        np.testing.assert_array_equal(signals["relative"], [[True, False]])
        self.assertFalse(signals["joint"].any())
        cal = study.Calibration({0: np.array([[0, 10]])}, {0: 12}, {0: 5}, 12)
        signals = cal.triggers(0, np.array([[8, 13]]))
        self.assertTrue(signals["relative"].any() and signals["global"].any())
        self.assertFalse(signals["joint"].any())
        self.assertTrue(cal.triggers(0, np.array([[14, 13]]))["joint"][0, 0])

    def test_localize_without_mutating_previous(self):
        cal = study.Calibration.learn({0: np.zeros((1, 5, 5))}, {})
        model = study.Fissure([], None, cal)
        prior = np.zeros((20, 20), bool)
        with (
            patch.object(
                study, "groups", return_value=[(0, [(3, 6, 10, None)])]
            ) as groups,
            patch.object(
                study.surface, "response", return_value=[np.ones((5, 5), "f")]
            ),
        ):
            result = model.options(None, prior)
            self.assertTrue(result["joint"][6:16, 3:13].all())
            self.assertEqual(result["joint"].sum(), 100)
            self.assertFalse(prior.any())
            prior[0, 0] = True
            self.assertIs(model.options(None, prior)["joint"], prior)
            groups.assert_called_once()
