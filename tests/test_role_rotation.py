import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.role_rotation import Rotation, aperture, select
from normal_parts.role_rotation_results import evaluate


class RotationTests(unittest.TestCase):
    def test_mask_is_symmetric(self):
        field = aperture(40)
        self.assertEqual(field[0, 0], 0)
        self.assertEqual(field[19, 19], 1)
        np.testing.assert_array_equal(field, np.rot90(field))

    def test_template_must_become_familiar(self):
        limits = [[0.2, 0.7, 0.1]]
        proposals = {0: ([0.99, 0.65, 0.3, 2, 0.8, 0.35],)}
        self.assertEqual(select(proposals, limits, "improved"), 0)
        self.assertIsNone(select(proposals, limits, "restored"))
        proposals[0][0][1] = 0.9
        self.assertEqual(select(proposals, limits, "recovered"), 0)
        proposals[0][0][5] = 0.75
        self.assertIsNone(select(proposals, limits, "recovered"))

    def test_projection_contains_upright_and_turned_regions(self):
        model = Rotation(Mock(), None, 20, [([-8, -3], [8, 3])], [], [], [])
        with patch.object(
            model, "measure", return_value=([[16, 16]], [[1, 1, 1, 4, 1, 0]])
        ):
            _, base, union = model.proposals(np.zeros((32, 32, 3), np.uint8))[0]
        self.assertTrue(union[base].all())
        self.assertTrue(union[23, 16])
        self.assertFalse(base[23, 16])

    def test_no_lost_hits_outside_union(self):
        data = {
            "limits": [[0.2, 0.6, 0.1]],
            "images": {
                "structural_anomalies/001": [
                    5,
                    {"0": [[1, 0.9, 0.5, 2, 0.9, 0.4], [3, 4], [2, 5]]},
                ]
            },
        }
        with self.assertRaises(ValueError):
            evaluate({"structural_anomalies/001": [5, 0, 0]}, data)

    def test_retains_prior_if_match_fails(self):
        from normal_parts.role_rotation import correct

        model = Mock()
        model.limits = [[0.1, 0.7, 0.01]]
        prior = np.eye(2, dtype=bool)
        rotated = np.ones((2, 2), bool)
        model.proposals.return_value = {
            0: ([0.95, 0.5, 0.4, 4, 0.9, 0.1], prior, rotated)
        }
        self.assertIs(correct(model, None, prior), prior)
        model.proposals.return_value = {
            0: ([0.95, 0.9, 0.4, 4, 0.9, 0.5], prior, rotated)
        }
        self.assertIs(correct(model, None, prior), rotated)

    def test_only_empty_prior_invokes_angle_check(self):
        from normal_parts.role_rotation import RotationFallback

        prior, angles = Mock(), Mock()
        mask = np.eye(2, dtype=bool)
        prior.predict.return_value = mask
        model = RotationFallback(prior, angles)
        self.assertIs(model.predict(None), mask)
        angles.proposals.assert_not_called()
        prior.predict.return_value = np.zeros_like(mask)
        angles.proposals.return_value = {}
        self.assertFalse(model.predict(None).any())
        angles.proposals.assert_called_once_with(None)
