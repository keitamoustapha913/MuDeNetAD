import unittest

import numpy as np
import torch

from patch_repair import contrast, detail
from patch_repair_report import audit, pool


class PositionTests(unittest.TestCase):
    def test_raster_alignment(self):
        image = np.random.default_rng(42).integers(0, 256, (128, 128, 3), dtype="B")
        for side in (32, 64):
            cells = detail(image, side).numpy()
            step = 128 // side
            pixels = image.reshape(side, step, side, step, 3) / 255
            np.testing.assert_allclose(cells[:, :, :3], pixels.mean((1, 3)), atol=2e-6)
            np.testing.assert_allclose(cells[:, :, 3:], pixels.std((1, 3)), atol=1e-4)

    def test_fit(self):
        bank = torch.tensor([[[0.0] * 6, [1.0] * 6]]).repeat(8, 1, 1)
        models = [contrast(bank, 7, steps=40) for _ in range(2)]
        sites = torch.tensor([0, 1])
        x = bank[0]
        self.assertTrue((models[0](x, sites) < models[0](x, sites.flip(0))).all())
        torch.testing.assert_close(models[0](x, sites), models[1](x, sites))

    def test_pooling(self):
        self.assertEqual(
            pool([[1, 10, 5, 10, 1, 2, 1, 50], [3, 40, 20, 20, 2, 1, 0, 30]]),
            [62.5, 35.0, 3, 1],
        )

    def test_replay(self):
        self.assertEqual(len(list(audit())), 10)

    def test_scaled(self):
        self.assertEqual(len(list(audit(True))), 12)
