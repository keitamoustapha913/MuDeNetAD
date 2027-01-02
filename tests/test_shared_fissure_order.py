import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import shared_fissure_order as study


class OrderTest(unittest.TestCase):
    def test_features_are_invariant_to_exchanging_predictors(self):
        rng = np.random.default_rng(42)
        z, avg = rng.normal(size=(2, 2, 8, 8)).astype("f")
        a = study.features(z, avg)
        b = study.features(z[::-1], avg[::-1])
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a[:, :, 2], (z - avg).min(0))
        self.assertEqual(a.shape, (8, 8, 8))

    def test_reverse_preserves_order_inside_each_group(self):
        original = study.cut.Fissure([], None, None)
        bank = {4: [1, 2], 1: [3], 3: [4, 5]}
        with (
            patch.object(study.cut.Fissure, "learn", return_value=original),
            patch.object(study.cut, "collect", return_value=bank),
            patch.object(study.cut.surface, "train") as train,
            patch.object(study.Study, "calibrate"),
        ):
            study.Study.learn([], [], 7)
            train.assert_called_once_with(
                [4, 5, 3, 1, 2], [4, 5, 3, 1, 2], 7, steps=800, edit=study.cut.slit
            )

    def test_fit_and_calibration_do_not_depend_on_network_order(self):
        def score(net, crops):
            return np.stack([c[::2, ::2, net].astype("f") / 40 - 3 for c in crops])

        rng = np.random.default_rng(31)
        crops = rng.integers(0, 256, (5, 80, 80, 3), dtype="B")
        bank = {3: list(crops[:2]), 7: list(crops[2:3])}
        valid = {3: [crops[3]], 7: [crops[4]]}
        state = torch.get_rng_state()
        with patch.object(study.cut, "scores", side_effect=score):
            a = study.Study.calibrate([], (0, 1), bank, valid, 42)
            b = study.Study.calibrate([], (1, 0), bank, valid, 42)
            z = study.paired(a.nets, valid[3])[0]
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        np.testing.assert_array_equal(a.response(3, z), b.response(3, z[::-1]))
        self.assertEqual(a.peak, b.peak)
        self.assertLessEqual(a.response(3, z).max(), a.peak)
        self.assertIsNone(dict(a.patches(3, z, 80))["learned"])

    def test_skip_existing_alarms(self):
        model = study.Study([], (), {}, {}, None, 0)
        prior = np.eye(10, dtype=bool)
        with patch.object(study.cut, "groups") as groups:
            self.assertIs(model.options(None, prior)["learned"], prior)
            groups.assert_not_called()
