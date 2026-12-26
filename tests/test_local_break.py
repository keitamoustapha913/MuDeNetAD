from unittest import TestCase

import numpy as np
import torch

from normal_parts.local_break import LocalBreak, damage
from normal_parts.local_break_results import audit, misses


class BreakTests(TestCase):
    def test_removal_targets_changed_foreground(self):
        image = np.full((64, 64, 3), 20, np.uint8)
        bg = image.copy()
        image[20:40, 12:53] = 190
        for smooth in (False, True):
            changed, target = damage(
                image, bg, np.random.default_rng(42), smooth=smooth
            )
            self.assertTrue(target.any())
            self.assertFalse(target[:18].any())
            self.assertGreater(
                np.abs(changed.astype(float) - image)[target > 0].mean(), 5
            )
            self.assertEqual(changed.dtype, np.uint8)
            self.assertEqual(target.dtype, np.float32)
        same, z = damage(bg, bg, np.random.default_rng(42), smooth=False)
        self.assertFalse(z.any())
        np.testing.assert_array_equal(same, bg)

    def test_small_fit_preserves_external_rng(self):
        images = np.full((4, 112, 128, 3), 25, np.uint8)
        for i, im in enumerate(images):
            im[12:80, 10 + 25 * i : 26 + 25 * i] = 185
        state = torch.get_rng_state()
        model = LocalBreak.learn(images, images[:2], 7, steps=1)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(set(model.limits), {"train", "val"})
        self.assertFalse(model.masks(images[0]))

    def test_silent_fallback_preserves_existing_warning(self):
        k = "structural_anomalies/1"
        a = {k: [10, 0, 2], "good/1": [0, 0, 0], "logical_anomalies/1": [1, 1, 1]}
        b = {**a, k: [10, 0, 0]}
        self.assertEqual(
            misses({"42": {"images": a}, "7": {"images": b}}), {k: [10, 2, 0]}
        )
        stage = {
            "limits": {"train": [1, 0.9], "val": [1, 0.9]},
            "images": {name: [t, {}] for name, (t, _, _) in a.items()},
        }
        stage["images"][k][1] = {f"train_peak_{i}": [6, 8] for i in (1, 5, 9)}
        r = audit(a, stage)["train_peak_1"]
        self.assertEqual(r["silent"]["changes"]["changed"], [])
        self.assertEqual(r["replace"]["changes"]["recovered"], [k])
