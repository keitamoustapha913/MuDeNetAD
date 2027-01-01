import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.shared_section import SectionReview, samples, select


class SectionTests(unittest.TestCase):
    def test_select_independent_and_guarded(self):
        opts = {"netpart": (0.9, 100)}
        self.assertEqual(select(0, opts), "netpart")
        self.assertIsNone(select(49, opts))
        self.assertEqual(select(50, opts), "netpart")
        self.assertEqual(select(400, opts), "netpart")
        self.assertIsNone(select(0, {"colorpart": (1, 100)}))

    def test_one_patch_per_learned_region(self):
        p = SimpleNamespace(regions=[(2, 1, 7, 3), (2, 3, 7, 8)])
        im = np.zeros((8, 8, 3), "B")
        im[3:] = 100
        x = samples(p, im)
        self.assertEqual(x.shape, (2, 12, 24, 3))
        self.assertFalse(x[0].any())
        self.assertTrue((x[1] == 100).all())

    def test_preserve_non_span(self):
        prior = SimpleNamespace(predict=lambda x: x)
        mask = np.eye(10, dtype=bool)
        self.assertIs(SectionReview(prior, None).predict(mask), mask)

    def test_compare_section_controls(self):
        from normal_parts.shared_section_report import apply, data, metrics, report

        for seed, hits in [(42, 64), (7, 62)]:
            b, p, rows = data(seed)
            chosen = apply(b, p, rows, select)
            color = apply(b, p, rows, lambda a, o: select(a, o, "color"))
            self.assertEqual(chosen, color)
            result = report(chosen)
            self.assertEqual(result["passed"], 13)
            scores = metrics(result["products"][p])
            self.assertEqual(scores[5], hits)
            self.assertGreater(scores[3], 85)
            for k, v in b[p].items():
                if not k.startswith("structural"):
                    self.assertEqual(chosen[p][k], v)
