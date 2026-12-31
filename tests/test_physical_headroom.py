import unittest

from physical_headroom import bounds, read, summarize


class PhysicalBoundsTest(unittest.TestCase):
    def test_exact_edits(self):
        base, grow, trim, miss = bounds(10, 6, 8)
        self.assertAlmostEqual(base, 12 / 18)
        self.assertAlmostEqual(base + grow, 20 / 22)
        self.assertAlmostEqual(base + trim, 12 / 16)
        self.assertEqual(miss, 0)
        self.assertEqual(bounds(5, 0, 9), (0, 0, 0, 1))
        self.assertEqual(bounds(5, 5, 5), (1, 0, 0, 0))
        with self.assertRaises(ValueError):
            bounds(5, 6, 7)

    def test_pair_per_photo_before_averaging(self):
        a, b = "p structural_anomalies/a 4 0 0 ", "p structural_anomalies/b 4 0 0 "
        left = read([a + "2 2", b + "0 0"])
        right = read([a + "0 0", b + "2 2"])
        for _, n, runs, shared in summarize(left, right):
            self.assertEqual(n, 2)
            self.assertEqual(shared, [0, 0, 0])
            self.assertEqual(runs[0][3], 50)
        with self.assertRaises(ValueError):
            list(summarize(left, {}))
        with self.assertRaises(ValueError):
            read([a + "2 2", a + "2 2"])
