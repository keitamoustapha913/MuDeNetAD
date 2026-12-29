import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_candidate_damage as damage


class CandidateDamageTests(unittest.TestCase):
    def test_patch_centers_and_color_order(self):
        image = np.zeros((30, 30, 3), "B")
        image[:15, :15, 1] = 255
        data = damage.patches([image], [[[2.0, 7.0, 7.0], [0.0, 22.0, 22.0]]], 9)
        self.assertEqual(data.shape, (1, 2, 24, 24, 3))
        self.assertTrue((damage.tensor(data)[0, 1] == 1).all())
        self.assertFalse(damage.tensor(data)[1].any())

    def test_boundaries_do_not_wrap_around(self):
        mask = damage.project((10, 12), (0, 0), 5, np.ones((24, 24), "f"))
        self.assertEqual(mask.sum(), 9)
        self.assertTrue(mask[:3, :3].all())

    def test_synthetic_negatives_have_no_damage(self):
        pos = torch.ones((8, 3, 24, 24))
        neg = torch.zeros_like(pos)
        for support in [None, torch.ones((1, 1, 24, 24))]:
            x, y = damage.simulate(pos, neg, 12, support)
            self.assertEqual(x.shape, (36, 3, 24, 24))
            self.assertFalse(y[:24].any())
            self.assertTrue(y[24:].any())

    def test_rotation_restores_prediction_coordinates(self):
        patches = np.zeros((2, 3, 24, 24, 3), "B")
        patches[:, 1, 4, 8, 2] = 255

        def fake(net, crops):
            return np.ones((2, 3)), crops[..., 2] / 255

        with patch.object(damage, "infer", side_effect=fake):
            _, mask = damage.rotations(None, patches)
        np.testing.assert_array_equal(mask, patches[..., 2] / 255)

    def test_review_uses_only_top_candidates_and_preserves_small_masks(self):
        rows = np.tile([[2, 6, 6], [1, 15, 15]], (4, 1, 1))
        truth = np.zeros((4, 24, 24), bool)
        truth[:, :10, :10] = True
        prior = [(False, False, n, 100, 0) for n in (0, 100, 12, 100)]
        val = (np.array([[2, 8]]), None)
        test = (
            np.array([[3, 8], [4, 7], [5, 7], [2, 9]]),
            np.ones((4, 2, 24, 24), "f"),
        )
        result = damage.review(prior, truth, rows, 5, val, test, 1)
        self.assertEqual([r[2] for r in result], [25, 25, 12, 100])
        self.assertEqual(result[1][-1], 25)
        self.assertEqual(
            damage.review(prior, truth, rows, 5, val, test, 1, blank=False)[0], prior[0]
        )

    def test_reproducibility_and_output_shape(self):
        x = np.random.default_rng(1).integers(256, size=(6, 4, 24, 24, 3), dtype="B")
        before = torch.get_rng_state()
        for aligned in (False, True):
            a, b = [damage.fit(x, 2, 7, steps=2, aligned=aligned) for _ in range(2)]
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
            for p, q in zip(a.parameters(), b.parameters(), strict=True):
                torch.testing.assert_close(p, q)
            scores, masks = damage.infer(a, x)
            self.assertEqual(scores.shape, (6, 4))
            self.assertEqual(masks.shape, (6, 4, 24, 24))

    def test_keep_non_mobile_routes(self):
        values = {42: {"predictable": 12}, 7: {"predictable": 15}}
        out = damage.extend(values, {42: {"joint": 3}})
        self.assertEqual(out[42]["joint"], 3)
        self.assertEqual(out[7], dict.fromkeys(damage.METHODS, 15))

    def test_require_density_agreement(self):
        from types import SimpleNamespace

        image = np.zeros((20, 20, 3), "B")
        tables = {f"density{i}": np.array([True]) for i in [1, 2, 3]}
        model = SimpleNamespace(tables=tables, limits=dict.fromkeys(tables, 0.0))
        self.assertTrue(damage.rare_mask(model, image).all())
        model.tables["density3"][0] = False
        self.assertIsNone(damage.rare_mask(model, image))

    def test_gap_check_respects_cutoff_and_preserves_local_masks(self):
        from types import SimpleNamespace

        from normal_parts import site_arc_gap as arc

        model = SimpleNamespace(
            pattern=np.zeros((25, 25)), population=SimpleNamespace(count=1, cutoff=1)
        )
        images = np.zeros((3, 64, 64, 3), "B")
        masks = np.ones((3, 64, 64), bool)
        points = np.array(
            [[[0.0, 20.0, 20.0]], [[2.0, 20.0, 20.0]], [[2.0, 20.0, 20.0]]]
        )
        prior = [(False, False, n, 4096, n) for n in [0, 30, 4096]]
        fake = SimpleNamespace(net=None, radii=(4, 8), limits=np.array([1.0, 2.0, 3.0]))
        output = (np.ones((3, 1, 128)), np.full((3, 1, 3), 2.5))
        with (
            patch.object(arc.ArcGap, "fit", return_value=fake),
            patch.object(arc, "measures", return_value=output),
        ):
            result, _ = damage.fit_gaps(
                model, [images] * 3, [(points,)] * 3, prior, masks, 42
            )
        self.assertEqual(result["gap_joint"], prior)
        self.assertEqual(result["gap_network"][:2], prior[:2])
        self.assertTrue(0 < result["gap_contrast"][2][2] < 4096)
