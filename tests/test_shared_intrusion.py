import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.shared_intrusion import IntrusionReview, choose, indices
from normal_parts.shared_intrusion_report import combine, metrics, read, report


class TestIntrusion(unittest.TestCase):
    def test_extreme_colors(self):
        for color in [(255, 255, 255), (0, 255, 0), (255, 0, 255), (0, 0, 0)]:
            v = indices(np.full((6, 6, 3), color, dtype="B"))
            self.assertTrue(((v >= 0) & (v < 64 * 96 * 96)).all())

    def test_no_override_outside_enclosure(self):
        prior = Mock()
        mask = np.eye(10, dtype=bool)
        prior.predict.return_value = mask
        palette = Mock()
        review = IntrusionReview(prior, palette, None)
        self.assertIs(review.predict(np.zeros((10, 10, 3), "B")), mask)
        palette.options.assert_not_called()

    def test_reject_weak_color_and_preserve_broad_alarm(self):
        weak = {"coarse1": 400, "fine1": 220, "fine3": 50}
        self.assertIsNone(choose(weak, 0, False))
        self.assertEqual(choose(dict(weak, fine3=180), 0, False), "coarse1")
        self.assertIsNone(choose(weak, 100000, True))
        self.assertEqual(choose({"net": 111}, 0, True), "net")
        self.assertIsNone(choose({"net": 111}, 111, True))

    def test_all_products(self):
        for seed, hits in [(42, 286), (7, 280)]:
            d = read(seed)
            revised = combine(*d)
            self.assertEqual(sum(map(len, revised.values())), 1568)
            before = report(d[0])
            after = report(revised)
            self.assertEqual(after["passed"], 11)
            self.assertEqual(metrics(after["all"])[5], hits)
            for p, r in d[0].items():
                for k, v in r.items():
                    if k.startswith("good") or (k.startswith("logical") and v[2]):
                        self.assertEqual(v, revised[p][k])
                old = metrics(before["products"][p])
                new = metrics(after["products"][p])
                for i in (0, 3, 4, 5, 6):
                    self.assertGreaterEqual(new[i], old[i])
