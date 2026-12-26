from unittest import TestCase

import numpy as np

from normal_parts.faint_copy import copy_object, examples
from normal_parts.local_tint import LocalTint, codes


class FaintCopyTests(TestCase):
    def test_mine_interior_examples_only(self):
        image = np.zeros((80, 80, 3), np.uint8)
        image[20:40, 20:40] = 200
        image[60:80, 60:80] = 180
        bank = examples([image])
        self.assertEqual(len(bank), 1)
        patch = np.full((64, 64, 3), 80, np.uint8)
        altered, mask = copy_object(patch, bank, np.random.default_rng(42))
        self.assertGreater(mask.sum(), 0)
        self.assertTrue(np.all((mask >= 0) & (mask <= 1)))
        self.assertTrue(np.all(patch == 80))
        self.assertTrue((altered != patch).any())

    def test_chroma_clamped_before_indexing(self):
        for color in ((255, 0, 255), (0, 255, 0), (255, 255, 255)):
            im = np.full((20, 20, 3), color, np.uint8)
            values = codes(im)
            self.assertGreaterEqual(values.min(), 0)
            self.assertLess(values.max(), 32 * 64 * 64)

    def test_uniform_surface_is_not_anomalous(self):
        im = np.full((20, 20, 3), 128, np.uint8)
        model = LocalTint.learn([im], [im])
        self.assertEqual(model.masks(im), {})

    def test_vote_requires_two_independent_proposals(self):
        from normal_parts.bag_transfer import agreement

        base = {"empty": [8, 0, 0], "active": [8, 3, 4]}
        first = {"images": {k: [8, {"3_0": [5, 7]}] for k in base}}
        second = {"images": {k: [8, {"3_0": [6, 8]}] for k in base}}
        blank = {"images": {k: [8, {}] for k in base}}
        self.assertEqual(agreement(base, [first, blank, blank], blank), base)
        result = agreement(base, [first, second, blank], blank)
        self.assertEqual(result["empty"], [8, 5, 7])
        self.assertEqual(result["active"], base["active"])
