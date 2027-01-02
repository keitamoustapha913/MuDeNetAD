import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import shared_dense_recount as recount


class RecountTests(unittest.TestCase):
    def test_constant_image_and_additive_lighting(self):
        im = np.full((192, 256, 3), 50, "B")
        patch_image = im.copy()
        patch_image[20:40, 15:30] = 150
        a, b, c = recount.normalize([im, patch_image, patch_image + 20], 15)
        self.assertTrue(torch.isfinite(a).all())
        self.assertEqual(a.abs().max(), 0)
        torch.testing.assert_close(b, c, atol=0.0001, rtol=0.0001)

    def test_window_clips_and_projects(self):
        mask = recount.window((384, 512), (0, 0), 5)
        self.assertEqual(mask.sum(), 36)
        self.assertTrue(mask[:6, :6].all())

    def test_search_is_restricted_to_the_learned_enclosure(self):
        x = torch.zeros(1, 1, 32, 32)
        x[0, 0, 9, 10] = 8
        x[0, 0, 20, 20] = 9
        area = np.zeros((32, 32), bool)
        area[:16, :16] = True

        def net(x):
            return x[:, :, 2:-2, 2:-2]

        scores, points = recount.scan(net, x, area, 5)
        self.assertEqual(float(scores[0, 0]), 8)
        self.assertEqual(points[0, 0].tolist(), [9, 10])

    def test_review_uses_only_validation_distractors_and_uncertain_substitutions(self):
        im = np.zeros((192, 256, 3), "B")
        xy = torch.tensor([[[8.0, 9.0], [10.0, 11.0]]] * 5)
        types = torch.tensor([[[1.0, 0.0], [0.6, 0.4]]] * 5)
        types[4, 1] = torch.tensor([0.0, 1.0])
        pred = torch.tensor([0, 1, 1, 3, 3])
        scores = torch.tensor([[10.0, 9.0, 3.0], [9.0, 3.0, 1.0], [12.0, 4.0, 3.9]])
        with (
            patch.object(recount, "fit", return_value=None),
            patch.object(
                recount,
                "scan",
                return_value=(scores, torch.ones(3, 3, 2, dtype=torch.long)),
            ),
        ):
            a, b, c = list(
                recount.corrections(
                    [im] * 5,
                    [im] * 3,
                    xy,
                    2,
                    7,
                    2,
                    42,
                    im[:, :, 0],
                    pred,
                    xy,
                    types,
                    0.8,
                )
            )
        self.assertEqual(a[1], 3)
        self.assertEqual(set(a[2]), {2})
        self.assertEqual(set(b[2]), {2})
        self.assertEqual(set(c[2]), {2, 3})
        self.assertTrue(c[2][3][20, 22])
