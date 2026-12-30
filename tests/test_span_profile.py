import unittest
from types import SimpleNamespace

import numpy as np
import torch

from normal_parts.read_report import read_report
from normal_parts.span_profile import Profile, fit, profile


class TestProfile(unittest.TestCase):
    def test_sparse_clutter_cannot_move_center(self):
        mask = np.zeros((96, 20), bool)
        mask[5:15] = True
        mask[:, 4:8] = False
        mask[-2:, 4:8] = True
        widths, centers = profile(mask, 10)
        np.testing.assert_allclose(centers, 0.95)
        np.testing.assert_allclose(widths[4:8], 0.2)
        self.assertFalse(profile(np.zeros_like(mask), 10).any())

    def test_noise_and_overlap(self):
        mask = np.zeros((60, 64), bool)
        mask[12:22] = True
        gap = SimpleNamespace(section=slice(None), width=10)
        frame = SimpleNamespace(project=lambda shape, region: region)
        samples = torch.tensor(np.stack([profile(mask, 10)] * 8))
        state = torch.random.get_rng_state()
        model = Profile(gap, fit(samples, 42), np.zeros(2))
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertEqual(model.predict(mask, frame, mask.shape), [None, None])
        noisy = mask.copy()
        noisy[:, 23:34] = False
        noisy[-2:, 23:34] = True
        hole, _ = model.predict(noisy, frame, mask.shape)
        self.assertTrue(hole[17, 28])
        self.assertFalse(hole[-1].any())
        mask[22:32, 23:] = True
        mask[12:22, 34:] = False
        _, step = model.predict(mask, frame, mask.shape)
        self.assertTrue(step[17, 28])
        self.assertTrue(step[26, 28])

    def test_paired_recount(self):
        from pathlib import Path

        from normal_parts.linked_scan_results import metrics

        root = Path(__file__).resolve().parents[1]
        data = read_report(root / "normal_parts_linked_scan_results.json.xz")
        for name, runs in data.items():
            for rows in runs.values():
                for row in rows.values():
                    a, b = row["profile"]
                    h, p = row["confirmed"]
                    self.assertTrue(0 <= a - h <= b - p)
                    if name != "splicing_connectors":
                        self.assertEqual((a, b), (h, p))
                if name == "splicing_connectors":
                    for exclude in (False, True):
                        before, after = [
                            metrics(rows, key, exclude_full=exclude)
                            for key in ("confirmed", "profile")
                        ]
                        self.assertGreater(after["mean"], before["mean"])
                        self.assertGreaterEqual(after["overlap"], before["overlap"])
                        self.assertEqual(after["clean"], before["clean"])
