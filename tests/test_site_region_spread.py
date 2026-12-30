import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import site_region_spread as spread


class RegionSpreadTests(unittest.TestCase):
    def test_learned_variation_and_mask(self):
        y, x = np.indices((22, 22))
        sample = np.repeat(((x + y) % 2).astype("f")[..., None], 3, axis=2)
        ids = np.zeros(x.shape, "B")
        ids[:, 12:] = 1
        sample[:, 12:] = 0
        predict = spread.fit([sample], ids, 3)
        self.assertEqual(predict(sample, x.shape), (0, None))
        query = sample.copy()
        query[6:12, 4:10] = 0
        strength, mask = predict(query, (44, 44))
        self.assertGreater(strength, 1)
        self.assertTrue(mask[16, 12])
        self.assertFalse(mask[:, 24:].any())

    def test_larger_predictions_are_not_reopened(self):
        images = np.zeros((4, 80, 80, 3), "B")
        ids = np.zeros((10, 10), "B")
        with (
            patch.object(spread, "load_normals", return_value=images),
            patch.object(spread.flow.sets, "discover", return_value=object()),
            patch.object(spread.flow.gaps, "regions", return_value=[1]),
            patch.object(spread.flow, "regions", return_value=ids),
            patch.object(spread, "read") as read,
        ):
            from pathlib import Path

            self.assertEqual(
                list(spread.inspect(Path("."), ["unused"], [576])), [(None, None, None)]
            )
            read.assert_not_called()
