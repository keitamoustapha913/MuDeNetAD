import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from normal_parts.read_report import read_report
from normal_parts.span_range import Range, supports
from normal_parts.span_range_results import compare


class TestRange(unittest.TestCase):
    def test_missing_support(self):
        mask = np.zeros((70, 161), bool)
        mask[10:20, :15] = True
        self.assertIsNone(supports(mask, (15, 146)))
        mask[35:55, -15:] = True
        np.testing.assert_allclose(supports(mask, (15, 146)), [[10, 14.5], [20, 44.5]])

    def test_learned_range_tracks_width(self):
        samples = []
        for width in (10, 30):
            for shift in range(-width, width + 1, 2):
                mask = np.zeros((80, 161), bool)
                mask[40 - width : 40 + width, :15] = True
                mask[40 - width : 40 + width, -15:] = True
                mask[38 + shift : 42 + shift, 15:-15] = True
                samples.append(mask)
        span = SimpleNamespace(samples=samples, bounds=(15, 146))
        gap = SimpleNamespace(span=span, section=slice(28, 133), width=4)
        state = torch.random.get_rng_state()
        model = Range.fit(gap, 42)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        small, large = [
            model.predict(supports(mask, span.bounds), gap)
            for mask in (samples[0], samples[-1])
        ]
        self.assertGreater(
            (large[1] - large[0]).mean(), 2 * (small[1] - small[0]).mean()
        )

    def test_archive(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "normal_parts_linked_scan_results.json.xz"
        )
        for product, runs in read_report(path).items():
            for rows in runs.values():
                if product != "splicing_connectors":
                    for row in rows.values():
                        self.assertEqual(row["path"], row["vacant"])
                        self.assertEqual(row["recolored"], [0, 0])
                    continue
                results = compare(rows)
                full, local, missing, misses = results["path"]
                self.assertEqual(full["clean"], results["vacant"][0]["clean"])
                self.assertLess(full["structural"], results["range"][0]["structural"])
                self.assertGreater(local["dice"], 80)
                for control in ("vacant", "straight", "unpaired"):
                    self.assertGreater(missing["dice"], results[control][2]["dice"])
                self.assertLess(misses, results["vacant"][3])
