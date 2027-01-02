import unittest

import numpy as np

from normal_parts.shared_pair_selection import (
    Surplus,
    candidates,
    describe,
    distractors,
    fit,
    residual,
    separation,
    size,
)


def example():
    mask = np.zeros((80, 170), bool)
    mask[30:50, 10:30] = True
    mask[30:50, 140:160] = True
    mask[2:27, 70:100] = True
    return candidates(mask, mask.astype("B") * 180, 5)


class SelectionTests(unittest.TestCase):
    def test_distance_vs_largest(self):
        labels, ids, d = example()
        by_size = residual(labels, ids, d, size)
        by_distance = residual(labels, ids, d, separation)
        self.assertEqual(by_distance.sum(), 750)
        self.assertEqual(by_size.sum(), 400)
        self.assertTrue(by_distance[12, 85])
        self.assertFalse(by_size[12, 85])

    def test_order_and_scale(self):
        labels, ids, d = example()
        a = residual(labels, ids, d, separation)
        b = residual(labels, ids[::-1], d[::-1], separation)
        np.testing.assert_array_equal(a, b)
        self.assertAlmostEqual(d[:, 4].sum(), (labels > 0).mean())
        f, _ = describe(d[None])
        g, _ = describe(d[None, ::-1])
        np.testing.assert_allclose(f, g[:, ::-1])

    def test_independent_synthetic_examples(self):
        labels, ids, d = example()
        group = distractors([d[1:]] * 16, 42)
        self.assertEqual(group.shape, (128, 3, 6))
        np.testing.assert_array_equal(group, distractors([d[1:]] * 16, 42))
        self.assertTrue((group[:, 2, :2] >= group[:, 2, 2:4] / 2).all())
        rank = fit(group, 42)
        for order in [[0, 1, 2], [1, 0, 2], [1, 2, 0]]:
            self.assertTrue(residual(labels, ids[order], d[order], rank)[12, 85])

    def test_empty_scene(self):
        blank = np.zeros((30, 30), "B")
        _, ids, d = candidates(blank, blank, 5)
        self.assertEqual(d.shape, (0, 6))
        self.assertEqual(len(ids), 0)
        detector = Surplus.__new__(Surplus)
        detector.methods = {}
        self.assertEqual(detector.locate(None, None), {})

    def test_fill_respects_previous_warning_and_margin(self):
        detector = Surplus.__new__(Surplus)
        detector.limit = 0.1
        empty = np.zeros((10, 10), bool)
        small = empty.copy()
        small[:1] = True
        large = ~small
        outputs = detector.combine(empty, small)
        self.assertTrue(outputs["fill_empty"].any())
        self.assertFalse(outputs["margin"].any())
        for mask in detector.combine(small, large).values():
            np.testing.assert_array_equal(mask, small)
        for mask in detector.combine(empty, large).values():
            np.testing.assert_array_equal(mask, large)
