import unittest

import numpy as np

from normal_parts.surface_slit import split
from normal_parts.surface_slit_results import compare


class SplitTests(unittest.TestCase):
    def test_seeded_masks_are_local_and_include_soft_edges(self):
        image = np.full((80, 80, 3), 130, np.uint8)
        for seed in range(12):
            edited, mask = split(image, None, np.random.default_rng(seed))
            repeat, target = split(image, None, np.random.default_rng(seed))
            np.testing.assert_array_equal(edited, repeat)
            np.testing.assert_array_equal(mask, target)
            self.assertTrue(((mask > 0) & (mask < 1)).any())
            self.assertTrue(0 <= mask.min() < mask.max() <= 1)
            self.assertGreater(np.abs(edited.astype(float) - 130)[mask > 0.5].mean(), 1)
            self.assertLess(mask.mean(), 0.5)
            self.assertTrue((image == 130).all())

    def test_only_empty_prior_masks_are_filled(self):
        base = {"a": (10, [[0, 0], [1, 2]]), "b": (10, [[1, 2], [0, 0]])}
        row = [10, [0, 0, 0, 1, 2, 0], [None, [[3, 5], [4, 7]]]]
        record = {"42": {"limits": [1] * 6, "images": {"a": row, "b": row}}}
        result = compare(base, record, 42)
        self.assertEqual(result["a"][1], [[1, 2]] * 5)
        self.assertEqual(result["b"][1], [[0, 0]] * 3 + [[3, 5], [4, 7]])
        self.assertEqual(compare(base, None, 42)["b"][1], [[0, 0]] * 5)
        row[1][4] = 1
        with self.assertRaises(ValueError):
            compare(base, record, 42)

    def test_inference_matches_neural_control_without_texture(self):
        from normal_parts.surface_indent import candidates
        from normal_parts.surface_slit import predict

        rng = np.random.default_rng(7)
        for limit in (0, 1, 3, 10):
            fields = list(rng.normal(size=(6, 32, 32)).astype("f"))
            limits = np.full(6, limit)
            options = next(candidates(fields, limits))
            expected = np.zeros((32, 32), bool) if options is None else options[0]
            np.testing.assert_array_equal(predict(fields[:3], limits[:3]), expected)
