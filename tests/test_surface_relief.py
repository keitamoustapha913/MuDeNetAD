import unittest

import numpy as np
import torch

from normal_parts.surface_relief import (
    ReliefNet,
    crops,
    dent,
    peaks,
    recover,
    viewscores,
)


class ReliefTests(unittest.TestCase):
    def test_synthetic_damage(self):
        image = np.full((64, 64, 3), 128, np.uint8)
        altered, label = dent(image, np.random.default_rng(42))
        replay, target = dent(image, np.random.default_rng(42))
        np.testing.assert_array_equal(altered, replay)
        np.testing.assert_array_equal(label, target)
        self.assertTrue(np.all((label >= 0) & (label <= 1)))
        self.assertGreater((label > 0).sum(), 0)
        self.assertLess((label > 0).sum(), label.size)
        self.assertTrue((altered[label > 0] != 128).any())
        self.assertTrue((image == 128).all())

    def test_four_rotations_are_mapped_back(self):
        torch.manual_seed(7)
        net = ReliefNet().eval()
        sample = np.random.default_rng(42).integers(
            256, size=(1, 128, 128, 3), dtype=np.uint8
        )
        reference = viewscores(net, sample)
        rotated = viewscores(net, np.rot90(sample, 1, (1, 2)))
        np.testing.assert_allclose(
            reference[1], np.rot90(rotated[1], -1, (1, 2)), atol=1e-6
        )

    def test_limit_and_interior(self):
        z = np.zeros((2, 3, 64, 64), "f")
        z[0, 1, 1, 1] = 7
        z[1, 2, 34, 32] = 3
        np.testing.assert_array_equal(peaks(z), [0, 3])
        self.assertFalse(recover(z[1], [[50, 50]] * 3, 40, (100, 100), 3).any())

    def test_recover_connected_area_only(self):
        z = np.full((1, 64, 64), -2, "f")
        z[0, 30:34, 29:34] = 1
        z[0, 31, 31] = 4
        z[0, 36, 36] = 1
        mask = recover(z, [[90, 60]], 64, (128, 160), 2)
        self.assertTrue(mask[60, 90])
        self.assertFalse(mask[69, 99])
        self.assertFalse(mask[10].any())
        crop = crops(
            np.repeat((mask * 255).astype("uint8")[:, :, None], 3, axis=-1),
            [[90, 60]],
            64,
        )
        self.assertEqual(crop.shape, (1, 128, 128, 3))
        self.assertTrue(crop[0, 64, 64].all())


class ReliefArchiveTests(unittest.TestCase):
    def test_validate_replacements(self):
        import json
        from pathlib import Path

        from normal_parts.evidence_context_results import verify
        from normal_parts.logical_scan_results import summarize
        from normal_parts.surface_relief import MODES

        root = Path(__file__).resolve().parents[1]

        def archive(name):
            return json.loads((root / f"normal_parts_{name}_results.json").read_text())

        rows = verify(archive("evidence_context"), root)["breakfast_box"]
        lines = archive("region_lines")
        results = archive("surface_relief")
        self.assertEqual(rows.keys(), results.keys())
        for seed, run in results.items():
            before = rows[seed] | lines[seed]["changes"]["color"]
            self.assertEqual(summarize(before), lines[seed]["reports"]["color"])
            self.assertEqual(run["changes"].keys(), MODES.keys())
            self.assertEqual(run["reports"].keys(), MODES.keys())
            self.assertTrue(np.all(np.array(run["limits"][0]) >= run["limits"][1]))
            for name, changes in run["changes"].items():
                for key, (t, h, p) in changes.items():
                    self.assertEqual(before[key], [t, 0, 0])
                    self.assertTrue(p > 0 and 0 <= h <= min(p, t))
                self.assertEqual(summarize(before | changes), run["reports"][name])
