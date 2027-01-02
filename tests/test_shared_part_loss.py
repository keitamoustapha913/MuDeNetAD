import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import shared_part_loss as study


class PartLossTest(unittest.TestCase):
    def test_crop_scale_and_border(self):
        image = np.zeros((440, 640, 3), "B")
        moving = SimpleNamespace(template=np.zeros((13, 13)), count=2, net=None)
        with patch.object(
            study.roaming,
            "dense",
            return_value=(None, np.array([[[50, 60], [1, 1], [50, 80]]])),
        ):
            row = study.crops(image, moving)
        self.assertEqual(len(row), 1)
        x, y, c = row[0]
        self.assertEqual((x, y, c.shape), (203, 163, (78, 78, 3)))

    def test_flat_reference_disables_training_without_changing_random_state(self):
        state = torch.get_rng_state()
        self.assertIsNone(study.train([np.zeros((32, 32, 3), "B")], 42))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_synthetic_target_is_confined_to_learned_material(self):
        ref = np.zeros((78, 78), "f")
        ref[25:60, 30:42] = 1
        image = np.full((78, 78, 3), 200, "B")
        a, m = study.synth(image, ref, np.random.default_rng(42))
        b, n = study.synth(image, ref, np.random.default_rng(42))
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(m, n)
        self.assertTrue(m.any())
        self.assertFalse(m[ref == 0].any())
        self.assertTrue((a[m] < 200).all())
        self.assertTrue((image == 200).all())

    def test_outline_excludes_disconnected_warnings(self):
        z = np.full((39, 39), -2, "f")
        z[5:12, 5:12] = 4
        z[25:32, 25:32] = 2
        m = study.outline(z, 78)
        self.assertTrue(m[14, 14])
        self.assertFalse(m[55, 55])
        self.assertFalse(study.outline(z - 4, 78).any())

    def test_vote_symmetry_and_learning(self):
        sample = np.arange(1024, dtype="f").reshape(32, 32) % 255
        data = [(-1.0, sample), (5.0, sample[::-1])]
        state = torch.get_rng_state()
        net = study.reviewer(data[:1], data[1:], 7)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        scores = study.votes([net], data)
        self.assertLess(scores[0, 0], scores[0, 1])
        np.testing.assert_allclose(
            scores, study.votes([net], [(s, c[::-1]) for s, c in data])
        )

    def test_median_rejects_outlier_and_strict_threshold_preserves_input(self):
        check = study.Check(None, None, [], {"peak": 1, "average": 2, "joint": 1})
        prior = np.zeros((80, 80), bool)
        crop = np.zeros((78, 78, 3), "B")
        with (
            patch.object(study, "crops", return_value=[(1, 1, crop)]),
            patch.object(study, "response", return_value=np.ones((1, 39, 39), "f")),
            patch.object(study, "votes", return_value=np.array([[1.0], [1.0], [10.0]])),
        ):
            masks = check.options(None, prior)
        self.assertIs(masks["joint"], prior)
        self.assertIs(masks["peak"], prior)
        self.assertEqual(masks["average"].sum(), 78**2)
        self.assertFalse(prior.any())

    def test_no_proposals_or_prior_warning(self):
        check = study.Check(None, None, [], {})
        with patch.object(study, "crops", return_value=[]) as find:
            mask = np.eye(10, dtype=bool)
            self.assertIs(check.options(None, mask)["joint"], mask)
            find.assert_not_called()
            self.assertFalse(check.options(None, mask & False)["joint"].any())
