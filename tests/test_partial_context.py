import json
import unittest
from pathlib import Path

import numpy as np

from normal_parts.inner_pattern import InnerPattern, footprint, put
from normal_parts.partial_context import normalized
from normal_parts.partial_context_results import recount, verify


class TestPartialContext(unittest.TestCase):
    def test_patch_invariance(self):
        x = np.arange(576, dtype=np.float32)[None]
        np.testing.assert_allclose(
            normalized(x, 8), normalized(3 * x + 20, 8), atol=1e-6
        )
        np.testing.assert_array_equal(normalized(np.ones_like(x), 8), 0)

    def test_shift(self):
        rng = np.random.default_rng(42)
        patch = np.full((48, 48), 200, np.uint8)
        pattern = rng.integers(10, 190, (24, 24), dtype=np.uint8)
        patch[17:41, 5:29] = pattern
        model = InnerPattern([pattern], [], 0, 0, 0)
        index, offset, quality, _ = model.match(np.repeat(patch[..., None], 3, axis=2))
        self.assertEqual(index, 0)
        np.testing.assert_array_equal(offset, [-7, 5])
        self.assertGreater(quality, 0.99)

    def test_surface_and_clipping(self):
        patch = np.full((36, 36, 3), 220, np.uint8)
        patch[11:24, 11:24] = 60
        mask = footprint(patch)
        self.assertTrue(mask[16, 16])
        self.assertFalse(mask[0, 0])
        shifted = put(mask, (48, 48), (0, 0))
        self.assertGreater(shifted.sum(), 0)
        self.assertLess(shifted.sum(), mask.sum())
        self.assertFalse(shifted[-1, -1])

    def test_invalid_support(self):
        key = "logical_anomalies/001"
        previous = {key: {"area": 100, "truth": 10, "path": [3, 4]}}
        record = {"images": {key: {"area": 100, "truth": 10, "paired": [4, 5]}}}
        with self.assertRaises(ValueError):
            recount(previous, record, "paired")

    def test_five_products(self):
        root = Path(__file__).resolve().parents[1]
        records = json.loads(
            (root / "normal_parts_partial_context_results.json").read_text()
        )
        results = verify(root, records)
        self.assertEqual(set(results), {("juice_bottle", "42"), ("juice_bottle", "7")})
        for run in results.values():
            self.assertEqual(run["paired"]["improved"], 22)
            self.assertEqual(run["paired"]["worse"], 0)
            self.assertGreater(run["paired"]["dice"], run["unfiltered"]["dice"])
            self.assertEqual(run["visible"]["improved"], 37)
            self.assertEqual(run["visible"]["worse"], 0)
            self.assertEqual(run["visible"]["overlap"], 121)
            self.assertGreater(run["visible"]["mean"], run["paired"]["mean"])
            for name in ("clean", "structural"):
                self.assertEqual(run["paired"][name], run["path"][name])
