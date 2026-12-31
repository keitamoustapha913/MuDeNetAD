import itertools
import unittest

import numpy as np

from occupancy_completion import zones
from profile_vote import resize
from tile_capacity import counts
from zone_capacity import bound, forced_zones


class ZoneCapacityTests(unittest.TestCase):
    def test_limit_covers_every_rendered_mask(self):
        labels = zones((5, 7), 2)
        shape = (33, 51)
        ids = forced_zones(labels, shape)
        area = np.bincount(ids.ravel(), minlength=5)[1:]
        rng = np.random.default_rng(42)
        for _ in range(10):
            truth = rng.random(shape) < 0.2
            hits = np.bincount(ids[truth], minlength=5)
            upper = bound(area, hits[1:], hits[0])
            optimistic = []
            for flags in itertools.product([False, True], repeat=4):
                selection = np.array(flags)
                mask = resize(selection[labels], shape)
                fixed = ids > 0
                np.testing.assert_array_equal(mask[fixed], selection[ids[fixed] - 1])

                def dice(pred, truth=truth):
                    return 200 * (pred & truth).sum() / (pred.sum() + truth.sum())

                self.assertLessEqual(dice(mask), upper + 1e-10)
                optimistic.append(dice(np.where(fixed, mask, truth)))
            self.assertAlmostEqual(max(optimistic), upper)

    def test_free_pixels_and_invalid_counts(self):
        self.assertEqual(bound(np.array([10]), np.array([0]), 2), 100)
        with self.assertRaises(ValueError):
            bound(np.array([1]), np.array([2]), 0)

    def test_partial_tiles_and_empty_tiles(self):
        y = np.array([0, 2, 2, 2])
        x = np.array([0, 2, 3, 4])
        area, hits = counts(y, x, (3, 5), 2)
        np.testing.assert_array_equal(area, [4, 2, 1])
        np.testing.assert_array_equal(hits, [1, 2, 1])
        self.assertAlmostEqual(bound(area, hits, 0), 600 / 7)
