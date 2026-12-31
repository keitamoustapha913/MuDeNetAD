import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from normal_parts import surface_core as core
from normal_parts.live_composition_check import overlay_rows


class SurfaceCoreTest(unittest.TestCase):
    def test_signed_contrasts(self):
        image = np.zeros((61, 61, 3), "B")
        image[29:32, 29:32] = 255
        data = core.tones(image)
        self.assertEqual(data.shape, (21, 21, 18))
        self.assertGreater(data[10, 10, 3], 0)
        self.assertLess(data[10, 12, 3], 0)
        self.assertTrue(np.isfinite(data).all())

    def test_contact_is_not_an_interior(self):
        y, x = np.indices((91, 151))
        union = ((x - 45) ** 2 + (y - 45) ** 2 < 36**2) | (
            (x - 105) ** 2 + (y - 45) ** 2 < 36**2
        )
        depth = cv.distanceTransform(union.astype("B"), cv.DIST_L2, 5)
        self.assertGreater(depth[45, 75], 12)
        selected = core.cores(depth, union, 12)
        self.assertTrue(selected[15, 15] and selected[15, 35])
        self.assertFalse(selected[15, 25])

    def test_wide_outline_requires_connected_support(self):
        score = np.zeros((10, 20), "f")
        score[5, 4] = 2
        broad = score.copy()
        broad[5, 15] = 3
        self.assertIs(core.extend(score, broad), score)
        broad[5, 5:15] = 1
        self.assertIs(core.extend(score, broad), broad)
        self.assertIs(core.extend(score, np.zeros_like(score)), score)

    def test_no_region_no_prediction(self):
        images = np.zeros((5, 50, 50, 3), "B")
        with patch.object(core.change_regions, "stable", return_value=[]):
            self.assertIsNone(core.fit_images(images, images))

    def test_replay_preserves_nonempty_masks(self):
        rows = {"p": {i: (30, [[i, i]]) for i in [0, 5]}}
        record = {"p": {"extended": {i: [30, 10, 20] for i in [0, 5]}}}
        with patch("normal_parts.live_composition_check.read", return_value=record):
            actual = overlay_rows(rows, cores="extended")
        self.assertEqual(actual["p"][0][-1][-1], [10, 20])
        self.assertEqual(actual["p"][5][-1][-1], [5, 5])

    def test_live_and_audit_use_same_bounded_outline(self):
        import torch

        train = np.zeros((6, 90, 90, 3), "B")
        train[:, :, :, 2] = 20
        mask = np.ones((90, 90), bool)

        def model(z):
            return 1 + z[:, 0]

        with (
            patch.object(core.change_regions, "stable", return_value=[mask]),
            patch.object(core.surface_choice, "choose", return_value=(0, None, None)),
            patch.object(core.interior_scales, "margin", return_value=9),
            patch.object(core.flow, "depth", return_value=np.full(mask.shape, 30, "f")),
            patch.object(
                core.flow.density,
                "fit",
                return_value=(model, torch.zeros(18), torch.ones(18)),
            ),
        ):
            live = core.fit_images(train, train)
            audit = core.fit_images(train, train, audit=True)
            test = train[0].copy()
            test[35:55, 35:55] = 200
            prior = np.zeros_like(mask)
            proposal = live(test, prior)
            self.assertTrue(proposal[45, 45])
            np.testing.assert_array_equal(proposal, list(audit(test))[-1])
            self.assertFalse(live(train[0], prior).any())
            self.assertIs(live(test, mask), mask)
