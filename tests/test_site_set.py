import unittest

import numpy as np

from normal_parts.extent_mass_results import read
from normal_parts.logical_scan_results import summarize
from normal_parts.site_mass import histogram
from normal_parts.site_set import allowed, measure, partition, sites


class SiteTest(unittest.TestCase):
    def test_assignment(self):
        points = np.array([[10, 10], [40, 10], [10, 40], [40, 40]])
        train = np.stack([points, points[::-1], np.roll(points, 1, axis=0)])
        val = np.stack([points[::-1], points + 10])
        centers, stable, complete = sites(train, val, 5)
        np.testing.assert_array_equal(centers, points)
        self.assertEqual(stable, 0.5)
        self.assertEqual(complete, 0.5)

    def test_ownership(self):
        labels, out = partition((40, 60), np.array([[10, 10], [30, 10]]))
        active = np.zeros_like(out)
        active[10, 10] = True
        active[10, 30:32] = True
        np.testing.assert_array_equal(measure(labels, active), [1, 2])
        self.assertTrue(out[-1, -1])
        self.assertFalse(out[10, 10])

    def test_histogram(self):
        x = np.zeros((2, 4, 4, 3), dtype="uint8")
        x[:, 2:] = 255
        labels = np.ones((4, 4), int)
        labels[2:] = 2
        counts, _ = histogram(x, labels)
        np.testing.assert_array_equal(counts, [[8, 0], [0, 8], [8, 0], [0, 8]])

    def test_nontrivial_split(self):
        self.assertTrue(allowed(2, 4, 1, 0.6))
        self.assertFalse(allowed(4, 4, 1, 0.3))
        self.assertFalse(allowed(2, 4, 1, 1))
        self.assertFalse(allowed(2, 4, 0.9, 0.6))

    def test_controls(self):
        for v, d in read("site_mass").values():
            for s in ("42", "7"):
                a, b = [
                    summarize({k: r[m + s] for k, r in d.items()})
                    for m in ["plain", "mass"]
                ]
                self.assertGreater(v["mass" + s][0], v["plain" + s][0])
                self.assertGreater(
                    b["logical_anomalies"]["dice"], a["logical_anomalies"]["dice"]
                )
