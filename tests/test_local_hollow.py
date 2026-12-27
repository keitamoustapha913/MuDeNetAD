import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.local_hollow import Hollow, describe, features, positive


class TestHollow(unittest.TestCase):
    def test_constant(self):
        im = np.full((64, 64, 3), 100, np.uint8)
        self.assertEqual(features(im)[1].shape, (0, 84))
        self.assertEqual(Hollow.learn(im[None], im[None]).masks(im), {})

    def test_minimum(self):
        im = np.full((80, 80, 3), 200, np.uint8)
        im[36:45, 36:45] = 20
        pts, f = features(im)
        np.testing.assert_array_equal(pts, [[40, 40]])
        self.assertEqual(f.shape, (1, 84))
        self.assertTrue(np.isfinite(f).all())

    def test_angle_origin(self):
        a = np.random.default_rng(42).integers(256, size=(3, 6, 24, 3))
        np.testing.assert_allclose(
            describe(a), describe(np.roll(a, 5, axis=2)), atol=1e-5
        )

    def test_synthetic_repeat(self):
        x = np.full((2, 52, 52, 3), 180, np.uint8)
        a = positive(x, 42, n=20)
        self.assertGreater(len(a), 0)
        np.testing.assert_array_equal(a, positive(x, 42, n=20))

    def test_same_location(self):
        pts = np.array([[10, 10], [20, 20]])
        models = [torch.nn.Identity(), torch.nn.Identity()]
        model = Hollow(models, {"train": [4, 4], "held": [1, 1]})
        with (
            patch("normal_parts.local_hollow.features", return_value=(pts, None)),
            patch(
                "normal_parts.local_hollow.scores",
                side_effect=[np.array([6, 0]), np.array([0, 5])],
            ),
        ):
            self.assertEqual(model.proposals(None), {})
        with (
            patch("normal_parts.local_hollow.features", return_value=(pts, None)),
            patch(
                "normal_parts.local_hollow.scores",
                side_effect=[np.array([6, 0]), np.array([4, 5])],
            ),
        ):
            result = model.proposals(None)
            self.assertEqual(set(result), {"held"})
            np.testing.assert_array_equal(result["held"], pts[0])


class TestExtent(unittest.TestCase):
    def test_synthetic_mask_preserves_edits(self):
        from normal_parts.spot_context import synthesize

        crops = np.full((12, 41, 41, 3), 200, np.uint8)
        im, mask = synthesize(crops, 42, return_masks=True)
        np.testing.assert_array_equal(im, synthesize(crops, 42))
        np.testing.assert_array_equal(im[~mask], crops[~mask])
        self.assertTrue(mask.any())

    def test_projection_clips_at_edges(self):
        from normal_parts.hollow_extent import extent

        net = torch.nn.Linear(19, 1)
        with torch.no_grad():
            net.weight.zero_()
            net.bias.fill_(1)
        img = np.zeros((80, 80, 3), np.uint8)
        out = extent(net, img, (3, 6))
        self.assertEqual(out.sum(), 24 * 27)
        self.assertTrue(out[23, 26])
        self.assertFalse(out[-1, -1])

    def test_existing_warning_preserved(self):
        from unittest.mock import Mock

        from normal_parts.hollow_extent import HollowInspector

        prior, detector = Mock(), Mock()
        mask = np.eye(4, dtype=bool)
        prior.predict.return_value = mask
        inspector = HollowInspector(prior, detector, Mock())
        self.assertIs(inspector.predict(None), mask)
        detector.proposals.assert_not_called()
