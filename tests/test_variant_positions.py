import unittest

import numpy as np

from normal_parts.variant_positions import align, denoiser, peak
from normal_parts.variant_positions_results import extend


class VariantPositions(unittest.TestCase):
    def test_learn_local_search_globally(self):
        patch = np.random.default_rng(4).normal(size=(9, 9)).astype("f")
        images = np.zeros((12, 60, 48), "f")
        for i, im in enumerate(images):
            x = 20 + i % 3
            im[16:25, x : x + 9] = patch
        template = align(images, (25, 20), (6, 6))
        other = np.zeros_like(images[0])
        other[39:48, 10:19] = patch
        self.assertEqual(peak(other, template)[:2], (14, 43))

    def test_swaps_recover_role_order(self):
        data = np.random.default_rng(5).normal(size=(128, 2, 2)) + [[15, 20], [15, 60]]
        model = denoiser(data, 42)
        estimate, error = model(data[:, ::-1].copy())
        self.assertTrue((estimate[:, 0, 1] < estimate[:, 1, 1]).all())
        self.assertGreater(error.min(), model(data)[1].max())

    def test_preserve_nonempty_and_reject_invalid_geometry_or_fusion(self):
        extra = [[2, 4], [3, 6], [1, 1], [1, 1]]
        record = {
            "score": 0.9,
            "counts": [11, 12],
            "turns": 0,
            "boxes": [[-1, 1, -1, 1]] * 2,
            "limits": [1, 2],
            "images": {"a": [4, extra]},
        }
        base = {"a": (4, [[0, 0]])}
        self.assertEqual(extend(base, record)["a"][1][-1], [1, 1])
        self.assertEqual(extend({"a": (4, [[0, 7]])}, record)["a"][1][-1], [0, 7])
        with self.assertRaises(ValueError):
            extend(base, {**record, "boxes": []})
        extra[-1] = [3, 6]
        with self.assertRaises(ValueError):
            extend(base, record)

    def test_route_each_product_record_separately(self):
        from unittest.mock import patch

        from normal_parts import variant_positions_results as audit

        base = {"a": (4, [[0, 0]])}
        products = {"p": None, "q": None}
        with patch.object(
            audit, "variant_rows", return_value=[("p", base), ("q", base)]
        ):
            rows = dict(audit.position_rows(products, 42, products))
        for name in products:
            self.assertEqual(rows[name]["a"][1], [[0, 0]] * 5)
