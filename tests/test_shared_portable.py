import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.shared_portable import PortableReview, reject


class PortableTests(unittest.TestCase):
    def test_require_two_scales(self):
        opts = {"raw": (0.1, 10), "medium": (0.8, 10), "wide": (0.9, 10)}
        self.assertFalse(reject(10, opts))
        opts["medium"] = (0.7, 10)
        self.assertTrue(reject(10, opts))
        self.assertFalse(reject(11, opts))
        self.assertFalse(reject(0, {}))

    def test_same_size_different_mask(self):
        old = np.eye(4, dtype=bool)
        prior = SimpleNamespace(predict=lambda im: old)
        model = SimpleNamespace(
            options=lambda im: [(k, (0.1, im)) for k in ("raw", "medium", "wide")]
        )
        review = PortableReview(prior, model)
        self.assertIs(review.predict(old[::-1]), old)
        self.assertFalse(review.predict(old).any())

    def test_replay_preserves_all_correct_pixels(self):
        from normal_parts.shared_portable_report import data, revise

        for seed in (42, 7):
            b, p, r = data(seed)
            revised = revise(b, p, r)
            changed = [k for k, v in revised[p].items() if v != b[p][k]]
            self.assertEqual(sum(k.startswith("good/") for k in changed), 2)
            for k in changed:
                self.assertEqual(b[p][k][1], 0)
                self.assertEqual(revised[p][k][2], 0)
