from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from normal_parts.cut_shape import fit, parts


class CutShapeTests(TestCase):
    def test_virtual_cuts_keep_each_end(self):
        body = np.zeros((31, 31), bool)
        body[10:20, 5:25] = True
        variants = list(parts(body, 100))
        self.assertEqual(len(variants), 6)
        for sign, part in variants:
            self.assertTrue(np.all(~part | body))
            self.assertTrue(90 <= part.sum() <= 110)
            self.assertEqual(part[11, 5], sign > 0)
            self.assertEqual(part[11, 24], sign < 0)

    def test_missing_extension_projected_only_when_absent(self):
        body = np.zeros((51, 51), bool)
        body[17:34, 9:13] = True
        body[22:28, 13:31] = True
        body[20:30, 31:34] = True
        diff = body.astype("f")
        diff[25, 34:47] = 1
        model = SimpleNamespace(body=body, diff=diff, limits={"contrast": 1.0})
        im = np.zeros((51, 51, 3), np.uint8)
        for sign, region in list(parts(body, 103))[1::3]:
            masks = fit(im, region, model)
            self.assertFalse((masks["0.0_3"] & region).any())
            self.assertEqual(masks["0.0_3"].sum() > masks["0.0_0"].sum(), sign > 0)

    def test_refine_preserves_color_and_shallow_cases(self):
        from normal_parts.cut_progress import refine

        previous = {k: [10, 2, 4] for k in "abcd"}

        def stage(keys, mode):
            return {
                "images": {
                    k: [10, {mode: [5, 6]} if k in keys else {}] for k in previous
                }
            }

        updated = refine(
            previous,
            stage("abc", "0.5_deep"),
            stage("b", "distinct_0.6_0.1"),
            stage("abd", "selected"),
            "selected",
        )
        self.assertEqual(updated, dict(previous, a=[10, 5, 6]))
