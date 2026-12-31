import unittest

import numpy as np

from normal_parts.texture_occupancy import calibrate, connected, discover, propose
from normal_parts.texture_occupancy_results import compare


class TestTextureOccupancy(unittest.TestCase):
    def test_persistent_region_follows_rotation(self):
        samples = np.zeros((5, 60, 80), "B")
        samples[:, 10:33, 8:38] = 20
        samples[:2, 37:, 42:] = 30
        region = discover(samples)
        self.assertTrue(region[16, 15])
        self.assertFalse(region[47, 60])
        np.testing.assert_array_equal(
            np.rot90(region), discover(np.rot90(samples, axes=(1, 2)))
        )
        self.assertIsNone(discover(np.zeros_like(samples)))

    def test_limits_are_independent_of_test_and_dilation(self):
        region = np.zeros((10, 10), bool)
        region[2:8, 2:8] = True
        train = np.stack([region] * 5)
        train[:2, 1, 3] = True
        valid = region.copy()
        valid[2, 2] = False
        score, model = calibrate(region, train, [valid])
        self.assertEqual(score, 1)
        self.assertIsNone(propose(valid, model, valid.shape))
        valid[3, 2] = False
        loss, (core, wide) = propose(valid, model, valid.shape)
        self.assertAlmostEqual(loss, 2 / 36)
        self.assertEqual(core.sum(), 2)
        self.assertEqual(wide.sum(), 3)
        self.assertIsNone(calibrate(region, ~train, [valid])[1])

    def test_replay_rejects_bad_fraction_and_retains_previous(self):
        b = {"a": (12, [(1, 2)]), "b": (12, [(0, 0)])}
        r = {
            "agreement": 0.9,
            "region": 10,
            "limit": 0.1,
            "images": {k: [0.2, 12, [[2, 4], [4, 6]]] for k in b},
        }
        r["connected"] = {key: [[2, 4], [4, 6]] for key in b}
        records = {"42": r, "7": r}
        rows = compare(b, records, 42)
        self.assertEqual(rows["a"][1][-1], (1, 2))
        self.assertEqual(rows["b"][1][-1], [4, 6])
        r["images"]["b"][0] = 0.14
        self.assertEqual(compare(b, records, 42)["b"][1][-1], (0, 0))
        r["images"]["a"][0] = 1.1
        with self.assertRaises(ValueError):
            compare(b, records, 42)

    def test_fill_holes_and_keep_largest_missing_area(self):
        view = np.ones((32, 32), bool)
        view[10:16, 10:16] = False
        view[:, :5] = False
        view[:, -2:] = False
        core = np.ones_like(view)
        narrow, wide = connected(view, core, (128, 128))
        self.assertTrue(narrow[60, 5])
        self.assertFalse(narrow[60, 127])
        self.assertFalse(wide[50, 50])
        self.assertGreater(wide.sum(), narrow.sum())
        for empty in connected(core, core, (128, 128)):
            self.assertFalse(empty.any())
