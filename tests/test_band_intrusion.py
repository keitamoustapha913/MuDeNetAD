import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.band_intrusion import Intrusion, choose, limits_from, occlude
from normal_parts.band_intrusion_results import compare


class IntrusionTests(unittest.TestCase):
    def setUp(self):
        self.stats = {"firm": [20, 110], "hard": [5, 30], "grow": [25, 150]}
        self.cal = [{"firm": [0, 50], "hard": [3, 10]}]
        self.limits = limits_from(self.cal)

    def test_artificial_damage_is_reproducible(self):
        crop = np.full((64, 64, 3), 120, "B")
        v, m = occlude(crop, np.random.default_rng(42))
        w, n = occlude(crop, np.random.default_rng(42))
        np.testing.assert_array_equal(v, w)
        np.testing.assert_array_equal(m, n)
        np.testing.assert_array_equal(v[m == 0], crop[m == 0])
        self.assertTrue((v != crop).any())
        self.assertTrue((crop == 120).all())

    def test_thresholds_and_protection(self):
        self.assertEqual(choose(self.stats, self.limits, 0, 600), "grow")
        self.assertIsNone(choose(self.stats, self.limits, 201, 600))
        self.stats["firm"][0] = 0
        self.assertIsNone(choose(self.stats, self.limits, 60, 600))
        self.assertEqual(choose(self.stats, self.limits, 50, 600), "grow")
        self.stats["hard"][1] = 10
        self.assertIsNone(choose(self.stats, self.limits, 0, 600))
        with self.assertRaises(ValueError):
            limits_from([])

    def test_grow_only_connected_regions(self):
        band = SimpleNamespace(
            cover=np.zeros((25, 20), bool), start=12, reverse=False, axis=0
        )
        model = Intrusion(None, band, (0, 25, 0, 20), None, None)
        raw = np.full((25, 20), -2.0, "f")
        raw[6:10, 5:7] = 1
        raw[7, 5] = 3
        raw[15:17, 5:7] = 1
        with patch.object(model, "observe", return_value=((0, 0), raw)):
            stats, masks = model.options(None)
        self.assertEqual(stats["grow"], [8, 8])
        self.assertEqual(masks["grow"].sum(), 8)
        self.assertFalse(masks["grow"][15, 5])

    def test_restore_rotated_crop(self):
        band = SimpleNamespace(cover=np.zeros((25, 20), bool), reverse=True, axis=1)
        model = Intrusion(None, band, (5, 10, 7, 9), None, None)
        full = model.restore(np.ones((5, 2), bool), (0, 0))
        self.assertEqual(full.shape, (20, 25))
        self.assertTrue(full[7:9, 15:20].all())

    def test_missing_profile(self):
        self.assertIsNone(Intrusion.fit(None, [], 42))

    def test_replay_does_not_select_using_overlap(self):
        rows = {"a": {"x": [10, 7, 30]}}
        data = {
            "a": {
                "cal": self.cal,
                "images": {"x": [10, self.stats, {"grow": [0, 150]}]},
            }
        }
        profiles = {"a": {"area": 600}}
        self.assertEqual(compare(rows, data, profiles)["a"]["x"], [10, 0, 150])
        self.assertEqual(rows["a"]["x"], [10, 7, 30])
        with self.assertRaises(ValueError):
            compare(rows, data, {})
        data["a"]["images"]["x"][0] = 12
        with self.assertRaises(ValueError):
            compare(rows, data, profiles)
