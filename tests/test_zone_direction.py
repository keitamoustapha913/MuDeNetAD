import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.zone_direction import ZoneDirection, fit, orient, response


class DirectionTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((80, 112, 3), "uint8")
        self.image[34:44, 44:60] = 220
        self.model = ZoneDirection()
        self.model.extension = self.model.sign = None
        self.model.limit = 10
        self.mask = np.zeros((80, 112), bool)
        self.mask[31:47, 45:65] = True

    def test_reverse_changes_sign(self):
        net = fit([self.image[20:61, 14:67]], 42, steps=2)
        pair = [self.image, self.image.copy()]
        pair[1][20:61, 14:67] = self.image[20:61, 14:67][::-1, ::-1]
        a, b = orient(net, pair)
        self.assertAlmostEqual(a, -b, places=5)

    def test_ambiguous_direction_abstains(self):
        ext = SimpleNamespace(contrast=None, net=lambda x: torch.ones((1, 32, 40)))
        items = [(self.image, np.eye(2, 3))]
        with (
            patch("normal_parts.zone_direction.crops", return_value=items),
            patch("normal_parts.zone_direction.orient", return_value=[0.1]),
        ):
            score, mask = response(ext, None, self.image)
        self.assertEqual(score, 0)
        self.assertFalse(mask.any())

    def test_only_new_alerts_require_strict_cutoff(self):
        blank = np.zeros_like(self.mask)
        with patch(
            "normal_parts.zone_direction.response", return_value=(10, self.mask)
        ):
            self.assertEqual(self.model.refine(self.image, blank, [])[1], [])
        with patch(
            "normal_parts.zone_direction.response", return_value=(11, self.mask)
        ):
            self.assertEqual(
                self.model.refine(self.image, blank, [])[1], ["zone_direction"]
            )

    def test_only_trim_overlapping_silhouette(self):
        small = self.mask.copy()
        small[:, 55:] = False
        with patch("normal_parts.zone_direction.response", return_value=(5, small)):
            mask, _ = self.model.refine(self.image, self.mask, ["zone_silhouette"])
            self.assertTrue(mask.sum() < self.mask.sum())
            self.assertTrue(mask[small].all())
            self.assertIs(
                self.model.refine(self.image, self.mask, ["missing"])[0], self.mask
            )
            other = np.roll(self.mask, 40, axis=1)
            self.assertIs(
                self.model.refine(self.image, other, ["zone_silhouette"])[0], other
            )

    def test_missing_extension(self):
        self.assertIsNone(ZoneDirection.learn(None, [], [self.image], 42))
