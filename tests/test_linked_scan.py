import unittest
from pathlib import Path

import numpy as np
import torch

from normal_parts.linked_scan_results import metrics, verify
from normal_parts.read_report import read_report
from normal_parts.span_break import inputs, traces, train_net


class TestLinkedScan(unittest.TestCase):
    def test_interpolate(self):
        mask = np.zeros((10, 7), bool)
        mask[1:4, :2] = True
        mask[5:8, 5:] = True
        w, y = traces(mask)
        np.testing.assert_array_equal(w, [3, 3, 0, 0, 0, 3, 3])
        np.testing.assert_array_equal(y, [2, 2, 3, 4, 5, 6, 6])
        self.assertFalse(traces(np.zeros_like(mask)).any())

    def test_synthetic_gap(self):
        samples = np.ones((32, 2, 64), np.float32)
        state = torch.random.get_rng_state()
        net = train_net(samples, 42)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        x = torch.tensor(samples[:1])
        x[:, 0, 25:34] = 0
        with torch.no_grad():
            output = net(inputs(x))[0, 0]
        self.assertGreater(float(output[28]), 0.0)
        self.assertLess(float(output[10]), 0.0)

    def test_all_images(self):
        root = Path(__file__).resolve().parents[1]
        records = read_report(root / "normal_parts_linked_scan_results.json.xz")
        verify(root, records)
        for name, runs in records.items():
            for rows in runs.values():
                for row in rows.values():
                    h, p = row["combined"]
                    a, b = row["continuity"]
                    self.assertTrue(0 <= a - h <= b - p)
                if name != "splicing_connectors":
                    self.assertEqual(
                        metrics(rows, "prior"), metrics(rows, "continuity")
                    )
                    continue
                for exclude in (False, True):
                    before, local, combined, final = [
                        metrics(rows, method, exclude_full=exclude)
                        for method in ("prior", "local", "combined", "continuity")
                    ]
                    self.assertGreater(local["mean"], before["mean"])
                    self.assertGreater(final["overlap"], combined["overlap"])
                    self.assertEqual(final["clean"], before["clean"])
                    if exclude:
                        self.assertEqual(local, combined)
                    else:
                        self.assertGreater(combined["dice"], local["dice"])
