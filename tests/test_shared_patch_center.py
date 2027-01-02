import unittest
from pathlib import Path

import numpy as np
import torch

from normal_parts.shared_patch_center import refine, run, sort_template, vacant


class CenterTests(unittest.TestCase):
    def test_quarter_cell_shift_recovers_template(self):
        pattern = torch.rand((1, 1, 11, 11), generator=torch.Generator().manual_seed(7))
        patch = pattern.repeat_interleave(4, 2).repeat_interleave(4, 3)
        images = torch.zeros(2, 1, 60, 60)
        images[0, :, 9:53, 6:50] = patch[0]
        images[1, :, 6:50, 10:54] = patch[0]
        template = pattern - pattern.mean()
        template = template / template.norm()
        fixed, aligned, best = refine(
            images, torch.tensor([[[7, 7]], [[7, 7]]]), template
        )
        torch.testing.assert_close(aligned, pattern.expand(2, -1, -1, -1))
        self.assertFalse(torch.allclose(fixed, aligned))
        self.assertTrue((best > 0.95).all())

    def test_stationary_samples_preserve_corner_footprints(self):
        coarse = torch.rand(1, 1, 14, 15)
        large = coarse.repeat_interleave(4, 2).repeat_interleave(4, 3)
        fixed, _, _ = refine(
            large, torch.tensor([[[5, 5], [8, 9]]]), coarse[:, :, :11, :11]
        )
        torch.testing.assert_close(fixed[0, 0], coarse[0, 0, :11, :11])
        torch.testing.assert_close(fixed[0, 1], coarse[0, 0, -11:, -11:])

    def test_sort_moves_crops_and_coordinates_together(self):
        values = torch.tensor([[0.4, 0.1, 0.9]])
        points = torch.tensor([[[1, 2], [3, 4], [5, 6]]])
        crops = torch.arange(3).reshape(1, 3, 1, 1)
        v, xy, x = sort_template((values, points, crops))
        self.assertEqual(x.flatten().tolist(), [2, 0, 1])
        self.assertEqual(xy[0, 0].tolist(), [5, 6])
        self.assertTrue((v[:, 1:] <= v[:, :-1]).all())

    def test_vacancy_removes_both_light_and_dark_changes(self):
        train = torch.full((8, 1, 20, 20), 0.5)
        test = train[:2].clone()
        test[0, 0, 6:12, 6:12] = 1
        test[1, 0, 6:12, 6:12] = 0
        area = np.ones((20, 20), dtype="B")
        area[:2] = 0
        for mask in vacant(train, test, area, 11):
            self.assertFalse(mask[8, 8])
            self.assertTrue(mask[15, 15])
            self.assertFalse(mask[:2].any())

    def test_distinct_roots(self):
        with self.assertRaises(ValueError):
            next(run([Path(".")] * 5))

    def test_baselines_replay_identity_and_trim_preserves_alarm_counts(self):
        root = Path(__file__).resolve().parents[1]
        previous = {
            tuple(v[:3]): v
            for v in (
                line.split()
                for line in (root / "shared_patch_identities_results.txt")
                .read_text()
                .splitlines()
            )
        }
        checked = set()
        for line in (root / "shared_patch_center_results.txt").read_text().splitlines():
            row = line.split()
            key = tuple(row[:3])
            if row[6] == "inactive":
                self.assertEqual(row, previous[key])
                checked.add(key)
            elif row[6] == "original":
                if previous[key][-1] == "unstable":
                    self.assertEqual(row[-1], "unstable_mix")
                else:
                    self.assertEqual(row[11:18], previous[key][-7:])
                checked.add(key)
            if len(row) > 11:
                self.assertEqual(len(row), 25)
                self.assertEqual(row[16], row[23])
        self.assertEqual(checked, set(previous))
