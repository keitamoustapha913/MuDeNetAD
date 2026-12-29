import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_gray_path as gray
from normal_parts import site_pair_damage as damage


class PairDamageTests(unittest.TestCase):
    def test_partial_and_whole_examples_leave_partner_unchanged(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            x = torch.ones(100, 2, 64)
            edited, rows, whole = damage.simulate(x)
        self.assertTrue(torch.equal(edited[:, 1], x[:, 1]))
        self.assertTrue(torch.equal(edited[:, 0] < 1, rows.bool()))
        self.assertTrue(torch.equal(whole[:, 0].bool(), rows.bool().all(1)))
        self.assertTrue(((rows.sum(1) > 0) & (rows.sum(1) < 64)).any())
        self.assertTrue((rows.sum(1) == 0).any())

    def test_two_outputs_repeat_without_consuming_random_state(self):
        initial = torch.get_rng_state()
        x = np.ones((3, 2, 64), "f")
        a, b = [damage.fit(x, 7, steps=2)(torch.from_numpy(x)) for _ in range(2)]
        torch.testing.assert_close(a, b)
        self.assertEqual(a[0].shape, (3, 64))
        self.assertEqual(a[1].shape, (3, 1))
        self.assertTrue(torch.equal(initial, torch.get_rng_state()))

    def test_mirrored_mask_projects_onto_rotated_frame(self):
        item = (None, (4, 6), np.eye(2, 3), 1)
        grid = np.zeros((4, 6), bool)
        grid[:, :2] = True
        pred = damage.project(item, grid, (6, 4), True)
        np.testing.assert_array_equal(pred, grid[:, ::-1].T)

    def test_trim_whole_footprint_only(self):
        model = damage.PairedDamage(None, False, None, np.arange(64), 0.9)
        pair = [(None, (64, 64), np.eye(2, 3), 0)]
        rows = np.ones(64, bool)
        with patch.object(model, "score", return_value=(0.95, 0, rows, True)):
            self.assertEqual(model.predict(pair, (64, 64), 0, 32).sum(), 64 * 32)
        with patch.object(model, "score", return_value=(0.95, 0, rows, False)):
            self.assertEqual(model.predict(pair, (64, 64), 0, 32).sum(), 64**2)
        with patch.object(model, "score", return_value=(0.9, 0, rows, True)):
            self.assertIsNone(model.predict(pair, (64, 64), 0))

    def test_missing_pairs_decline(self):
        self.assertIsNone(damage.PairedDamage.learn([[], []], [[]], 42))
        prior = [(False, True, 23, 30, 20)]
        result = damage.extend(None, {7: {"shared": prior}}, {})
        self.assertEqual(set(result[7]), set(damage.METHODS))
        for rows in result[7].values():
            self.assertIs(rows, prior)

    def test_gray_features_ignore_color_at_fixed_intensity(self):
        a = np.full((30, 40, 3), 76, "B")
        b = np.zeros_like(a)
        b[:, :, 2] = 255
        np.testing.assert_allclose(gray.features(a, 6), gray.features(b, 6))

    def test_gray_path_and_detached_material_are_separate(self):
        model = SimpleNamespace(
            orient=lambda x: x, cut=1, response=None, gap=24, width=3, axis=False
        )
        image = np.zeros((20, 40, 3), "B")
        score = torch.full((20, 30, 1), -10.0)
        score[3:7, :] = 10
        score[10:15, 10:20] = 10
        with patch.object(gray, "ends", return_value=[(0, 0, 5, 20), (35, 0, 5, 20)]):
            span, path, extra = gray.components(model, image, lambda x: score)
        self.assertEqual(span, 1)
        self.assertEqual(path.sum(), 120)
        self.assertEqual(extra.sum(), 50)
        self.assertFalse((path & extra).any())

    def test_empty_proposal_preserves_previous_row(self):
        row = (False, True, 1, 1, 1)
        self.assertIs(damage.revise(row, np.zeros((2, 2), bool), None), row)
        self.assertEqual(
            damage.revise(row, np.ones((2, 2), bool), np.array([[1, 0], [0, 0]], bool)),
            (False, True, 4, 1, 1),
        )

    def test_gray_validation_keeps_missed_paths_in_denominator(self):
        from normal_parts import site_gray_path_check as check

        model = SimpleNamespace(orient=lambda x: x, axis=False)
        image = np.zeros((4, 8, 3), "B")
        mask = np.ones((4, 4), bool)
        pred = np.zeros((4, 8), bool)
        pred[:, 2:6] = True
        with (
            patch.object(check, "extract", return_value=(2, mask)),
            patch.object(gray, "components", side_effect=[None, (1.0, pred, None)]),
        ):
            n, recovered, totals, dice = check.validate(model, [image, image], None)
        self.assertEqual((n, recovered, totals), (2, 1, [32, 16, 16]))
        self.assertAlmostEqual(dice, 200 / 3)
