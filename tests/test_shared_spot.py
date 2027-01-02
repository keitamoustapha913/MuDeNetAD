import unittest
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np
import torch

from normal_parts.shared_spot import Inspector, Spot, candidates, margins
from normal_parts.shared_surface_scale import fit_scale, views, window
from normal_parts.shared_surface_swap import response


class SpotTest(unittest.TestCase):
    def test_candidate_maps_pixel_center_back_to_source(self):
        image = np.zeros((220, 230, 3), "B")
        small = np.zeros((80, 80, 3), "B")
        with patch(
            "normal_parts.shared_spot.context.peaks",
            return_value=[np.array([63.5, 63.5, 5])],
        ):
            ((a, role, center, size),) = candidates(
                image, [("role", [(20, 10, 129, small)])]
            )
        self.assertEqual(role, "role")
        self.assertEqual(a.shape, (41, 41, 3))
        np.testing.assert_array_equal(center, [84, 74])
        self.assertEqual(size, 20)

    def test_combine_at_one_point_after_role_calibration(self):
        models = dict.fromkeys(["raw", "ratio"])
        limits = {"raw": {"a": 1, "b": 2}, "ratio": {"a": 2, "b": 4}}
        with patch(
            "normal_parts.shared_spot.context.score",
            side_effect=[np.array([0, 5, 4]), np.array([3, 0, 3])],
        ):
            scores = margins(None, ["a", "b", "b"], models, limits)
        np.testing.assert_array_equal(scores["joint"], [0, -1, 1])

    def test_skip_missing_roles_and_preserve_existing_warning(self):
        self.assertIsNone(Spot.learn([], [], [], 42))
        spot = Spot([], {}, {"raw": {}}, False)
        prior = np.eye(10, dtype=bool)
        base = Mock()
        base.predict.return_value = prior
        self.assertIs(Inspector(base, spot).predict(None), prior)
        prior[:] = False
        self.assertIs(Inspector(base, None).predict(None), prior)
        self.assertIs(Inspector(base, spot).predict(None), prior)

    def test_views_change_resolution_only(self):
        x = np.indices((160, 160)).sum(0) % 2
        image = np.repeat((255 * x).astype("B")[..., None], 3, axis=2)
        source = image[10:148, 12:150]
        small = cv.resize(source, (80, 80), interpolation=cv.INTER_AREA)
        items = [("a", [(12, 10, 138, small)])]
        native = next(views(image, items))[1][0]
        reduced = next(views(image, items, reduced=True))[1][0]
        self.assertEqual(native[:3], reduced[:3])
        np.testing.assert_array_equal(native[-1], source)
        self.assertLess(reduced[-1].std(), source.std())
        edited, mask = window(source, None, np.random.default_rng(42))
        self.assertEqual(edited.shape, (80, 80, 3))
        self.assertTrue(mask.any())

    def test_variable_output_size_and_validation_separation(self):
        net = torch.nn.Conv2d(6, 1, 1, 2, bias=False)
        with torch.no_grad():
            net.weight.fill_(1)
        for side in [80, 137, 138]:
            crop = (0, 0, side, np.zeros((side, side, 3), "B"))
            pred = response(net, [crop])
            self.assertEqual(pred.shape, (1, (side + 1) // 2, (side + 1) // 2))
            valid = (0, 0, side, np.full_like(crop[-1], 255))
            model = fit_scale([], net, [[("a", [crop])], [("a", [valid])]], 1)
            np.testing.assert_allclose(model.references["a"][0], pred[0])
            self.assertGreater(model.limits["a"]["relative"], 0)
