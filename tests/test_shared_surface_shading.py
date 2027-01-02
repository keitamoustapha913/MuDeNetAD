import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts import shared_surface_shading as shading


class ShadingTest(unittest.TestCase):
    def setUp(self):
        self.image = np.random.default_rng(42).integers(
            256, size=(80, 80, 3), dtype=np.uint8
        )
        self.score = np.zeros((40, 40), "f")
        self.score[18:23, 18:23] = 2

    def test_artificial_cut_preserves_source_and_has_known_mask(self):
        saved = self.image.copy()
        for kind in ("pit", "tear"):
            edit, mask = shading.edit(self.image, np.random.default_rng(7), kind)
            self.assertTrue(mask.any())
            self.assertGreater((edit[mask > 0] != self.image[mask > 0]).sum(), 0)
            np.testing.assert_array_equal(self.image, saved)

    def test_unrotate_responses_before_averaging(self):
        class Color(torch.nn.Module):
            def forward(self, x):
                return x[:, :1]

        z = shading.response(Color(), [self.image])
        np.testing.assert_allclose(z[0], self.image[:, :, 0] / 127.5 - 1, atol=1e-6)

    def test_border_and_isolated_pixel_do_not_qualify(self):
        self.score[:3] = 1
        self.score[10, 12] = 1
        ((mask, values),) = shading.candidates(self.image, self.score)
        self.assertEqual(mask.sum(), 25)
        self.assertEqual(values[0], 2)
        self.assertGreater(values[1], 0)
        self.assertAlmostEqual(values[2], 2 * values[1])

    def test_constant_surface_has_no_texture_support(self):
        ((_, values),) = shading.candidates(np.full_like(self.image, 128), self.score)
        self.assertAlmostEqual(values[2], 0, places=3)

    def test_empty_calibration_abstains(self):
        v = shading.limits([self.image], [self.score * 0])
        self.assertTrue(np.isinf(v).all())

    def test_healthy_example_can_only_tighten_limit(self):
        obj = shading.Review([], None, {0: np.zeros(3), 1: np.full(3, 1000.0)})
        with (
            patch.object(
                shading, "collect", return_value={i: [self.image] for i in [0, 1]}
            ),
            patch.object(shading, "response", return_value=[self.score]),
        ):
            obj.calibrate([])
        self.assertEqual(obj.extended[1], 1000)
        self.assertGreater(obj.extended[0], 0)
        ((_, flags),) = obj.decisions(0, self.image, self.score)
        self.assertEqual(flags, (True, True, True, False))

    def test_nonempty_prediction_bypasses_network(self):
        obj = shading.Review([], None, {})
        prior = self.score > 0
        self.assertIs(obj.options(None, prior)["calibrated"], prior)

    def test_unsupported_collection_preserves_original(self):
        with patch.object(shading, "parts_for", return_value=[]):
            self.assertIsNone(shading.Review.learn([], [], 7))
        base = Mock()
        base.predict.return_value = self.score > 0
        self.assertIs(
            shading.Inspector(base, None).predict(None), base.predict.return_value
        )

    def test_extra_images_reach_both_calibrations(self):
        with (
            patch.object(shading.Review, "learn") as review,
            patch.object(shading.Previous, "learn") as previous,
        ):
            shading.Inspector.learn([], list(range(98)), [101], 7, extra=iter([98, 99]))
            self.assertEqual(
                list(review.return_value.calibrate.call_args.args[0]), [96, 97, 98, 99]
            )
            self.assertEqual(previous.call_args.kwargs["extra"], [98, 99])
