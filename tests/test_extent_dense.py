import json
import lzma
import unittest

import numpy as np

from normal_parts.extent_dense import calibrate, outline
from normal_parts.extent_reliability import combine, encode, simulate
from normal_parts.extent_vote import report


class DenseTest(unittest.TestCase):
    def setUp(self):
        self.expected = np.array([40, 70])
        self.limits = (self.expected, 7.0, 1.0)
        self.patterns = []
        for end in self.expected:
            pattern = np.zeros((49, 106), "uint8")
            pattern[18:31, 2:end] = 1
            self.patterns.append(pattern)
        self.grid = np.stack(
            [
                np.mgrid[:49, :106][::-1].transpose(1, 2, 0) + [0, 50 * i]
                for i in range(3)
            ]
        )

    def test_only_overrepresented_type_marked(self):
        record = (np.array([4, 3, 2]), np.array([40, 70, 40]), self.grid)
        mask = outline((150, 110), record, self.limits, self.patterns)
        self.assertTrue(mask[24, 30] and mask[124, 30])
        self.assertFalse(mask[74].any())
        self.assertFalse(
            outline((150, 110), record, self.limits, self.patterns, extra=False).any()
        )

    def test_mismatch_and_boundary(self):
        record = (np.array([4, 3, 1]), np.array([40, 55, 40]), self.grid)
        mask = outline((150, 110), record, self.limits, self.patterns)
        self.assertTrue(mask[74, 60])
        self.assertFalse(mask[74, 30] or mask[124, 30])

    def test_paired_representation_invariant_to_order(self):
        data = np.float32([[[3, 4, 0], [40, 70, 10]], [[4, 3, 0], [70, 40, 10]]])
        a, b = encode(data, self.expected)
        np.testing.assert_array_equal(a, b)
        original = data.copy()
        ref, fake = simulate(data, 42)
        np.testing.assert_array_equal(data, original)
        np.testing.assert_array_equal(ref, self.expected)
        self.assertTrue((fake[::2, 1, 0] == fake[::2, 1, 1]).all())
        with self.assertRaises(ValueError):
            simulate(np.ones_like(data), 42)

    def test_replay_preserves_all_existing_warnings_when_filling(self):
        with lzma.open("normal_parts_extent_dense.xz") as f:
            archive = json.load(f)
        for name, s, k, baseline in report():
            if k != 3:
                continue
            run = archive[name][s]
            self.assertEqual(run["details"].keys(), baseline.keys())
            self.assertEqual(len(run["validation"]), 60)
            val = [(np.array(a), np.array(b)) for a, b in run["validation"]]
            _, _, threshold = calibrate(val)
            trial = combine(run, int(s))
            for key, base in baseline.items():
                if base[2]:
                    self.assertEqual(run["methods"]["fill"][key], base)
                if run["details"][key][0][2] <= threshold:
                    self.assertEqual(run["methods"]["extra"][key], base)
                for method in trial.values():
                    self.assertEqual(method[key][0], base[0])
                    self.assertIn(
                        method[key],
                        [run["methods"][m][key] for m in ("extra", "dense")],
                    )
