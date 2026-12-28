import itertools
import unittest

import cv2 as cv
import numpy as np
import torch

from normal_parts import site_spectral_mask as mask
from normal_parts.site_spectral_mask_check import best, counts, evaluate


class MaskTest(unittest.TestCase):
    def test_grid_oracle_matches_exhaustive_masks_on_uneven_grid(self):
        truth = np.arange(35).reshape(5, 7) % 4 == 0
        cells = counts(truth, 2)[None]
        dice = []
        for bits in itertools.product((0, 1), repeat=4):
            pred = (
                cv.resize(
                    np.array(bits, "B").reshape(2, 2),
                    (7, 5),
                    interpolation=cv.INTER_NEAREST,
                )
                > 0
            )
            dice.append(200 * (pred & truth).sum() / (pred.sum() + truth.sum()))
        self.assertAlmostEqual(best(cells[:, 0] / cells[:, 1], cells)[0], max(dice))
        self.assertAlmostEqual(best(np.ones((1, 2, 2)), cells)[0], dice[-1])

    def test_larger_outline_never_changes_image_decisions(self):
        fields = np.array([[[3, 1], [0, 2]], [[2, 1], [0, 1]]])
        fixed = mask.masks(fields, 2, 2)
        broad = mask.masks(fields, 2, 0)
        np.testing.assert_array_equal(fixed.any((1, 2)), broad.any((1, 2)))
        self.assertEqual(fixed.sum(), 1)
        self.assertEqual(broad.sum(), 3)
        with self.assertRaises(ValueError):
            mask.masks(fields, 2, 3)

    def test_healthy_area_is_included_in_pooled_dice(self):
        cells = counts(np.array([[1, 0], [0, 0]], bool), 2)[None]
        fields = np.array([[[3, 0], [0, 0]], [[0, 3], [0, 0]]])
        result = evaluate(fields, cells, np.full((1, 4), 2), 2, 1)
        np.testing.assert_allclose(result, [50, 100, 100, 0, 1, 1])

    def test_training_preserves_inputs_and_rng(self):
        data = np.random.default_rng(42).random((8, 9, 9)).astype("f")
        old = data.copy()
        state = torch.get_rng_state()
        net = mask.fit([data], 7, steps=4)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

        def transform(x):
            return mask.decode(net, x)

        alarm, outline = mask.limits(data, transform)
        self.assertLessEqual(outline, alarm)
        self.assertAlmostEqual(alarm, np.quantile(transform(data).max((1, 2)), 0.95))
        np.testing.assert_array_equal(old, data)
        self.assertEqual(mask.limits(data, np.zeros_like), (0, 0))

    def test_one_frozen_decoder_can_inspect_multiple_collections(self):
        from normal_parts.grid_context import describe

        rng = np.random.default_rng(16)
        images = rng.integers(0, 256, (30, 39, 47, 3), dtype="B")
        grids = np.stack([describe(image, 4) for image in images])
        shared = mask.SharedMask.learn([grids[:10], grids[10:20]], 42)
        saved = [
            p.detach().clone()
            for m in (shared.context, shared.decoder)
            for p in m.parameters()
        ]
        for start in (0, 10):
            detector = shared.adapt(grids[start : start + 10], grids[20:25])
            self.assertIs(detector.decoder, shared.decoder)
            fields = detector.fields(grids[25:])
            chosen = mask.masks(fields, detector.alarm, detector.outline)[0]
            direct = detector.predict(images[25])
            self.assertEqual(direct.shape, (39, 47))
            np.testing.assert_array_equal(
                direct,
                cv.resize(chosen.astype("B"), (47, 39), interpolation=cv.INTER_NEAREST)
                > 0,
            )
        current = [p for m in (shared.context, shared.decoder) for p in m.parameters()]
        for before, after in zip(saved, current, strict=True):
            self.assertTrue(torch.equal(before, after))
