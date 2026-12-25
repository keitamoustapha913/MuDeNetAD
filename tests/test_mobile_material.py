import unittest

import numpy as np
import torch

from normal_parts.mobile_material import evidence, fit, verify


class MaterialTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((40, 60, 3), "uint8")
        self.mask = np.ones((40, 60), bool)

    def test_require_contrast(self):
        self.assertIsNone(fit(np.stack([self.image] * 4), 42))
        self.assertIsNone(fit([], 42))

    def test_pool_across_batches_at_edges(self):
        def net(x):
            return 5 * x[:, 0, 8, 8, None]

        self.image[:2] = 255
        self.assertGreater(evidence(net, self.image, self.mask), 4)
        self.image[:] = 0
        self.image[0, 0] = 255
        self.assertLess(evidence(net, self.image, self.mask), 0)

    def test_only_broad_alerts_eligible(self):
        def weak(x):
            return torch.zeros(len(x), 1)

        for event in ("scene_damage", "unexplained_detail"):
            mask, name = verify(weak, self.image, self.mask, event)
            self.assertEqual(name, "none")
            self.assertFalse(mask.any())
        for event in ("local_damage", "missing", "extra", "boundary"):
            mask, name = verify(None, self.image, self.mask, event)
            self.assertIs(mask, self.mask)
            self.assertEqual(name, event)

    def test_strong_evidence_preserves_map(self):
        mask, name = verify(
            lambda x: torch.full((len(x), 1), 4.0),
            self.image,
            self.mask,
            "scene_damage",
        )
        self.assertEqual(name, "scene_damage")
        self.assertIs(mask, self.mask)

    def test_seed_repeat(self):
        images = np.zeros((32, 40, 60, 3), "uint8")
        images[:6] = 255
        a, b = [fit(images, 42, steps=2) for _ in range(2)]
        for x, y in zip(a.parameters(), b.parameters(), strict=True):
            self.assertTrue(torch.equal(x, y))
