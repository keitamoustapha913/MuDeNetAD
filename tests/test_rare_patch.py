import unittest

import numpy as np
import torch

from normal_parts.rare_local import background, calibrate, segment
from normal_parts.rare_patch import edit, features, fit, indices, outline, tables
from normal_parts.rare_patch_results import compare, merge, records


class RareTest(unittest.TestCase):
    def test_distance_separates_unseen_color(self):
        im = np.full((160, 160, 3), 120, "uint8")
        table = tables([im] * 3)
        changed = im.copy()
        changed[:, :, 2] = 240
        self.assertEqual(indices(im).shape, (12, 40, 40))
        self.assertEqual(features(table, im)[:, :, 0].max(), 0)
        self.assertGreater(features(table, changed)[:, :, 0].min(), 0)

    def test_simulation_and_control_are_repeatable(self):
        im = np.full((200, 200, 3), 120, "uint8")
        a, b, xy = edit(im, np.zeros_like(im), np.random.default_rng(42))
        c, d, uv = edit(im, np.zeros_like(im), np.random.default_rng(42))
        self.assertEqual(xy, uv)
        self.assertTrue(b.any())
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(b, d)
        self.assertTrue(np.all(im == 120))
        data = torch.ones(5, 24, 16, 16), torch.zeros(5, 16, 16)
        self.assertTrue(torch.equal(fit(data, 7, 2)(data[0]), fit(data, 7, 2)(data[0])))

    def test_no_alarm_on_calibration_set(self):
        rng = np.random.default_rng(23)
        sample = rng.normal(size=(10, 60, 60)).astype("f")
        shift = background(sample[:5])
        limits = calibrate(sample[5:], shift)
        for im in sample[5:]:
            self.assertFalse(segment(im, shift, limits, im.shape, multi=True).any())
        self.assertTrue(
            segment(sample[0] + 10, shift, limits, (240, 240), multi=True).all()
        )

    def test_components_require_trigger(self):
        image = np.zeros((80, 80), "f")
        image[2:10, 2:10] = 2
        image[55:60, 55:60] = 0.6
        mask = outline(image, 1, image.shape)
        self.assertTrue(mask[4, 4])
        self.assertFalse(mask[56, 56])

    def test_precedence_uses_no_overlap(self):
        a = {"a": [10, 0, 1], "b": [10, 0, 0]}
        b = {"a": [10, 10, 10], "b": [10, 10, 10]}
        self.assertEqual(merge(a, b), {"a": a["a"], "b": b["b"]})
        with self.assertRaises(ValueError):
            merge(a, {})

    def test_all_methods_cover_all_products(self):
        rows = list(compare(records()))
        self.assertEqual(len(rows), 15 * 6)
        self.assertEqual(len([v for _, n, v in rows if n == "all"]), 15)

    def test_confirmation_requires_all_three_and_empty_baseline(self):
        from normal_parts.rare_confirm_results import apply

        prior = {
            "item": {"a": [5, 0, 0], "b": [5, 0, 2], "c": [5, 0, 0], "d": [5, 0, 0]}
        }
        rows = {
            m: {k: [5, 0, 4] for k in prior["item"]}
            for m in ["meanmax", "42max", "42joint"]
        }
        rows["42max"]["d"] = [5, 0, 0]
        counts = {"item": {"rows": rows}}
        evidence = {
            "item": {
                "held": [1.0],
                "validation": [1.0],
                "test": {"a": 2.0, "b": 2.0, "c": 1.0, "d": 2.0},
            }
        }
        actual = apply(prior, counts, evidence, "42")
        self.assertEqual(actual["item"], {**prior["item"], "a": [5, 0, 4]})

    def test_main_benchmark_and_changes(self):
        from normal_parts.five_product_audit import audit
        from normal_parts.rare_confirm_results import before, current

        for seed, expected in [("42", 46), ("7", 47)]:
            old = before(seed)
            new = current(seed)
            scores = {(n, g): metrics for n, g, metrics in audit(new)}
            self.assertTrue(all(v[-1] for v in scores.values()))
            self.assertEqual(scores["all", "structural_anomalies"][2:4], (expected, 2))
            self.assertEqual(scores["all", "logical_anomalies"][2], 0)
            for name in old:
                for key, v in old[name].items():
                    if v[2] or not key.startswith("structural_anomalies/"):
                        self.assertEqual(v, new[name][key])
