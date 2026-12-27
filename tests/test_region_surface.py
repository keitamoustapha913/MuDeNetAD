import unittest

import numpy as np

from normal_parts.region_surface import choose, measurements, peak_component
from normal_parts.region_surface_results import replay


class SurfaceTests(unittest.TestCase):
    def setUp(self):
        keys = (
            "fine0",
            "fine0Mass",
            "broad0",
            "broad0Mass",
            "pale0",
            "smooth0",
            "rough0",
            "summary",
            "extreme",
        )
        self.limits = dict.fromkeys(keys, 10)
        self.scores = dict.fromkeys(keys, 5)
        self.sizes = dict.fromkeys(keys, 20)
        self.sizes["fill0"] = 900

    def choice(self, prior):
        return choose([1000], self.limits, self.scores, self.sizes, prior)

    def test_selects_connected_peak_in_region(self):
        field = np.array([[8, 0, 1], [0, 0, 2], [1, 0, 3]])
        region = field < 8
        np.testing.assert_array_equal(
            peak_component(field, region),
            field == np.array([[-1, -1, 1], [-1, -1, 2], [-1, -1, 3]]),
        )
        self.assertFalse(peak_component(-field, region).any())

    def test_multiscale_features(self):
        x = measurements(np.zeros((40, 50, 3), np.uint8))
        self.assertEqual(x.shape, (14, 17, 18))
        self.assertTrue(np.isfinite(x).all())

    def test_mass_recovers_low_peak(self):
        self.scores["fine0Mass"] = 11
        self.assertEqual(self.choice(0), "fine0")
        self.sizes["fine0"] = 300
        self.assertIsNone(self.choice(0))

    def test_avoid_trim_empty_or_partial(self):
        self.assertEqual(self.choice(1000), "fill0")
        self.assertIsNone(self.choice(999))
        self.sizes["fill0"] = 100
        self.assertIsNone(self.choice(1000))

    def test_protect_material_change(self):
        self.scores["pale0"] = 20
        self.assertEqual(self.choice(350), "pale0")
        self.scores["extreme"] = 11
        self.assertIsNone(self.choice(350))

    def test_protect_large_warning_when_local_evidence(self):
        self.assertEqual(self.choice(1100), "clear")
        self.scores["rough0"] = 11
        self.assertIsNone(self.choice(1100))

    def test_replay_checks_coverage(self):
        with self.assertRaises(ValueError):
            replay({"a": {}}, {}, "full")
        with self.assertRaises(ValueError):
            replay({"a": {}}, {"a": {"images": {"x": []}}}, "full")
