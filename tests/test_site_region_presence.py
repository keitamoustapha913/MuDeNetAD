import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.site_region_joint import joint
from normal_parts.site_region_presence import Region, fit, measure, outline


class TestRegionPresence(unittest.TestCase):
    def test_synthetic_labels_and_rng(self):
        x = np.stack([np.full((12, 14), i, dtype="f") for i in range(3)])[None]
        before = torch.get_rng_state()
        net, mu, sd = fit(x, 42)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        with torch.no_grad():
            pred = net((torch.from_numpy(x[0, :, 0]) - mu) / sd).argmax(-1)
        self.assertEqual(pred.tolist(), [0, 1, 2])

    @patch("normal_parts.site_region_joint.fit")
    def test_joint_balances_layouts_and_keeps_background_labels(self, fit_mock):
        a, b = [
            np.full((n, k, 4, 14), v, dtype="f") for n, k, v in [(3, 3, 0), (2, 4, 1)]
        ]
        joint([a, b], 7)
        x = fit_mock.call_args.args[0]
        self.assertEqual(x.shape, (1, 7, 8, 14))
        self.assertFalse(x[0, :3].any())
        self.assertTrue(x[0, 3:].all())
        joint([a, b], 7, True)
        y = fit_mock.call_args.args[0]
        self.assertEqual(x.sum(), y.sum())
        self.assertFalse(np.array_equal(x, y))

    @patch("normal_parts.site_region_presence.features")
    def test_layout_offset(self, features):
        features.return_value = np.array(
            [[[0.0, 0.0, 12.0, 0.0], [0.0, 0.0, 0.0, 12.0]]], dtype="f"
        )
        model = torch.nn.Identity(), torch.zeros(4), torch.ones(4)
        scores = measure(
            model, None, [np.array([[True, False]]), np.array([[False, True]])], 2
        )
        self.assertTrue((scores > 0.99).all())

    def test_track_motion_and_registration(self):
        part = SimpleNamespace(
            box=(8, 8, 4, 6), extent=np.array([1, 2]), dims=np.array([4, 6])
        )
        mask = outline((20, 20), None, SimpleNamespace(parts=[part]), (2, -1), [True])
        self.assertEqual(mask.sum(), 60)
        self.assertTrue(mask[7:17, 5:11].all())

    @patch("normal_parts.site_region_presence.measure", return_value=np.array([0.78]))
    def test_relaxed_threshold_and_fallback(self, score):
        box = Mock()
        box.groups = {"learned": [SimpleNamespace(mask=np.ones((2, 2), bool))]}
        box.options.return_value = ({}, {})
        model = Region(box, None, None, None, None, np.array([[0.80], [0.95], [0.94]]))
        prev = np.eye(8, dtype=bool)
        opts = model.options(np.zeros((8, 8, 3)), prev)
        self.assertTrue(opts[2].all())
        for i in (0, 1, 3, 4, 5):
            self.assertIs(opts[i], prev)


class TestMixture(unittest.TestCase):
    def test_require_both_loss_and_surplus(self):
        from normal_parts.site_region_mixture import score

        low, high = score(
            np.array([[0.15, 0.45, 0.4], [0.4, 0.4, 0.2]]),
            np.array([[0.05, 0.35, 0.60], [0.3, 0.4, 0.3], [0.1, 0.55, 0.35]]),
        )
        np.testing.assert_array_equal(low, [True, False, False])
        np.testing.assert_array_equal(high, [True, False, True])

    def test_vanishing_mode_is_never_required(self):
        from normal_parts.site_region_mixture import score

        low, _ = score(np.array([[0.0, 1.0], [0.5, 0.5]]), np.array([[0.0, 1.0]]))
        self.assertFalse(low.any())
