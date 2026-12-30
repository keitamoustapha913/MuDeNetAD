import unittest

import numpy as np
import torch

from normal_parts import site_opening_texture as review


class OpeningTextureTests(unittest.TestCase):
    def test_only_connected_nearby_texture_is_retained(self):
        mask = np.zeros((80, 80), bool)
        mask[30:40, 30:40] = True
        active = np.zeros_like(mask)
        active[32:36, 38:76] = True
        active[13:17, 31:37] = True
        result = review.extend(mask, active, 20)
        self.assertTrue(result[mask].all())
        self.assertTrue(result[33, 51])
        self.assertFalse(result[33, 70])
        self.assertFalse(result[14, 34])

    def test_only_nonempty_learned_masks_are_cached(self):
        full = np.ones((10, 12), bool)
        empty = np.zeros_like(full)
        cache = {}
        rows = [(full, None), (full, empty), (None, full)]
        self.assertEqual(list(review.capture(rows, cache)), rows)
        self.assertEqual(list(cache), [2])
        self.assertIs(cache[2], full)
        self.assertEqual(list(review.inspect(None, [], [0, 0, 1], cache, 20, 7)), [])

    def test_prediction_cannot_read_the_two_detail_targets(self):
        self.assertFalse(set(review.CONTEXT) & set(review.DETAIL))
        x = review.features(np.zeros((8, 10, 3), "B"))
        self.assertEqual(x.shape, (8, 10, 7))
        net = torch.nn.Linear(5, 2, bias=False)
        model = net, torch.zeros(7), torch.ones(7)
        before = review.residual(x, model)
        x[..., review.DETAIL] += 2
        np.testing.assert_allclose(review.residual(x, model), before + 2)

    def test_flat_photo_preserves_original_mask(self):
        image = np.zeros((40, 60, 3), "B")
        mask = np.zeros(image.shape[:2], bool)
        mask[8:21, 13:27] = True
        model = torch.nn.Linear(5, 2), torch.zeros(7), torch.ones(7)
        for out in review.predict(image, mask, model, (0, 1, 100), 12):
            np.testing.assert_array_equal(out, mask)
