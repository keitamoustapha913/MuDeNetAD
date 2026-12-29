import unittest

import numpy as np

from normal_parts import site_pair_attention as pair


class PairAttentionTest(unittest.TestCase):
    def setUp(self):
        self.row = np.array(
            [[10, 30, 20, 40, 800, 20, 50], [150, 30, 20, 40, 800, 160, 50], [0] * 7],
            float,
        )

    def test_axis_and_order(self):
        rows = self.row[None]
        self.assertEqual(pair.geometry(rows), (400, 0))
        vertical = rows[:, [1, 0, 2]][:, :, [1, 0, 3, 2, 4, 6, 5]]
        self.assertEqual(pair.geometry(vertical), (400, 1))
        np.testing.assert_array_equal(pair.canonical(vertical, 1), rows)
        rows[0, 2, 4] = 800
        self.assertIsNone(pair.geometry(rows))

    def test_sampling_and_padding(self):
        im = np.ones((140, 180), "i")
        im[49:52] = 511
        crop = pair.sample(im, self.row)
        np.testing.assert_array_equal(crop, pair.sample(im, self.row[[1, 0, 2]]))
        self.assertEqual(crop[0, 0], 512)
        hist = pair.histograms(crop[None])
        self.assertAlmostEqual(hist.sum(), 131)
        self.assertEqual(hist[0, 511], 3)
        active = pair.contrast(crop[None])
        self.assertTrue(active[511])
        self.assertFalse(active[1])
        self.assertFalse(pair.contrast(np.full_like(crop[None], 512)).any())
        np.testing.assert_array_equal(pair.offsets(crop[None], active), [[0, 0]])

    def test_zero_evidence_and_known_color(self):
        hist = np.zeros((2, 512), "f")
        hist[0, 3] = 1
        weights = np.zeros(512)
        weights[3] = 1
        _, pred = pair.measure(hist, (weights, np.full(512, 7.0)))
        np.testing.assert_allclose(pred, [7, 0], atol=1e-5)

    def test_gap_and_size_are_separate(self):
        def detect(amount, shift=0):
            return pair.outline(
                (100, 180),
                self.row,
                400,
                140,
                amount,
                5,
                shift,
                (4, 6),
                [60, 40],
                [5, 5],
                self.row[:2, 5:],
                np.zeros(512, bool),
                np.zeros((100, 180), "i"),
            )

        base, alignment, size, control = detect(5)
        self.assertFalse(base.any() or alignment.any() or control.any())
        self.assertTrue(size[25, 20])
        self.assertFalse(size[50, 90])
        self.assertTrue(detect(0)[0][50, 90])
        self.assertTrue(detect(5, 15)[1][50, 90])

    def test_attention_learns_alternating_sizes(self):
        hist = np.zeros((20, 512), "f")
        hist[::2, 0] = 6
        hist[1::2, -1] = 6
        sizes = np.tile([30, 80], 10)
        model = pair.learn(hist, sizes, 42, steps=150)
        np.testing.assert_allclose(pair.measure(hist, model)[1], sizes, atol=1)
