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

    def test_confirmed_growth_respects_connectivity(self):
        from normal_parts.break_agreement import additions

        m = np.zeros((4, 10), bool)
        m[2, 0] = True
        a = m.copy()
        a[2, 1:4] = True
        a[2, 8] = True
        b = a.copy()
        b[2, 3] = False
        out = additions(m, a, b)
        self.assertEqual(int(out["common"].sum()), 3)
        self.assertEqual(int(out["joined"].sum()), 4)
        self.assertTrue(out["pair"][2, 8])
        b[2, 0] = False
        self.assertTrue(np.array_equal(additions(m, a, b)["joined"], m))

    def test_omitted_comparison_is_rejected(self):
        from normal_parts.break_agreement_results import replay

        x = {"k": [10, {"val_mass_1": [1, 4]}]}
        with self.assertRaises(ValueError):
            replay({"k": [10, 1, 2]}, {"k": {}}, [x, x], "val_mass_1", "common")

    def test_scene_calibration_leaves_parameters_and_momentum_intact(self):
        from normal_parts.discontinuity import SurfaceNet
        from normal_parts.scene_calibration import calibrate

        net = SurfaceNet().eval()
        original = [p.detach().clone() for p in net.parameters()]
        images = np.full((4, 128, 128, 3), 40, dtype=np.uint8)
        calibrate(net, images)
        self.assertFalse(net.training)
        self.assertTrue(
            all(
                torch.equal(p, q)
                for p, q in zip(original, net.parameters(), strict=True)
            )
        )
        self.assertEqual(net.first[0][1].momentum, 0.1)
        self.assertEqual(int(net.first[0][1].num_batches_tracked), 1)
