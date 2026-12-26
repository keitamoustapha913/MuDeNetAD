from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from normal_parts.contrast_pair import Agreement
from normal_parts.contrast_pair_results import select


class TestPair(TestCase):
    def test_requires_shared_pixels(self):
        a, b = Mock(), Mock()
        x = np.array([True, False, True])
        a.masks.return_value = {"3_0": x, "7_0": x, "11_0": x}
        b.masks.return_value = {"3_0": ~x, "7_0": np.array([False, True, True])}
        maps = Agreement([a, b]).masks(None)
        self.assertEqual(set(maps), {"7_0", "7_0_union"})
        np.testing.assert_array_equal(maps["7_0"], [False, False, True])
        self.assertTrue(maps["7_0_union"].all())

    def test_overlap_fraction_ignores_true_hits(self):
        prior = [5, 0, 1]
        for hits in (0, 3):
            maps = {"a": [hits, 3], "a_union": [hits, 6]}
            self.assertEqual(select(prior, maps, "a", 0.5), [5, hits, 3])
            self.assertIs(select(prior, maps, "a", 0.6), prior)
        with self.assertRaises(ValueError):
            select(prior, {"a": [1, 3], "a_union": [0, 6]}, "a", 0)
