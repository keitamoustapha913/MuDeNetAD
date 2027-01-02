import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import shared_dense_sector as sector


class SectorTests(unittest.TestCase):
    def setUp(self):
        self.fields = np.zeros((6, 1, 16, sector.ANGLES), dtype=np.uint8)
        self.fields[:, :, 6:10] = 200

    def test_requires_interior_band(self):
        self.assertEqual(sector.bounds(self.fields), (6, 9))
        self.assertIsNone(sector.bounds(self.fields * 0))
        self.fields[:, :, 0] = 200
        self.assertIsNone(sector.bounds(self.fields))

    def test_corruption_keeps_controls_and_unselected_rays(self):
        x = torch.ones(8, 16, sector.ANGLES)
        y, target = sector.corrupt(x, 6)
        self.assertFalse(target[:2].any())
        self.assertTrue(target[2:].any(1).all())
        self.assertTrue(torch.equal((y != x).any(1), target.bool()))

    def test_circular_equivariance_and_repeatability(self):
        x = self.fields.copy()
        x[..., :10] = 0

        def run(fields):
            return sector.predict(sector.fit(self.fields, 6, 42, steps=2), fields)

        np.testing.assert_allclose(
            run(np.roll(x, 7, -1)), np.roll(run(x), 7, -1), atol=1e-6
        )

    def test_reject_background_and_strong_matches_and_prefer_plug(self):
        logits = np.full((6, 1, sector.ANGLES), -1.0)
        logits[2:, :, :12] = 3
        self.fields[-1, :, :4] = 180
        old = [np.zeros((25, 25), bool) for _ in range(4)]
        with (
            patch.object(sector, "fit"),
            patch.object(sector, "predict", return_value=logits),
        ):
            out = sector.compare(
                self.fields,
                np.array([[5], [5], [-1], [6], [2], [2]]),
                np.full((6, 1, 2), 12),
                1,
                2,
                old,
                42,
                1,
            )
        joint = out["joint"]
        self.assertFalse(joint[0].any() or joint[1].any())
        self.assertTrue(joint[2][12, 19])
        self.assertFalse(joint[2][12, 12])
        self.assertTrue(joint[3][12, 12])
        self.assertFalse(any(m.any() for m in old))
