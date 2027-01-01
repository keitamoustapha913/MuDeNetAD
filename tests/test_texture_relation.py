import unittest

import numpy as np
import torch

from texture_relation import candidates, exchange, neighborhoods, train


class RelationTest(unittest.TestCase):
    def test_center_is_excluded_from_both_rings_even_at_edge(self):
        for i, j in [(0, 0), (10, 10), (20, 21)]:
            image = np.zeros((63, 65, 3), "B")
            y, x = 3 * i + 1, 3 * j + 1
            image[max(0, y - 4) : y + 5, max(0, x - 4) : x + 5] = 255
            grid = neighborhoods(image)
            self.assertAlmostEqual(grid[i, j, 0, 0], 1)
            np.testing.assert_array_equal(grid[i, j, 1:], 0)

    def test_exchanges_only_the_center_within_each_photo(self):
        x = torch.arange(2 * 4 * 3 * 6).view(2, 4, 3, 6)
        swapped = exchange(x)
        self.assertTrue(torch.equal(swapped[:, :, 1:], x[:, :, 1:]))
        self.assertTrue(torch.equal(swapped[:, 0, 0], x[:, -1, 0]))
        self.assertTrue(torch.equal(swapped[:, 1:, 0], x[:, :-1, 0]))

    def test_repeated_fits_match_and_peaks_map_to_the_image(self):
        rng = np.random.default_rng(42)
        image = rng.integers(0, 256, (75, 80, 3), dtype=np.uint8)
        x = neighborhoods(image)
        outputs = []
        for _ in range(2):
            model = train(x, 42, steps=2)
            result = dict(candidates(image, {42: model}))
            self.assertEqual(len(result), 3)
            for points in result.values():
                self.assertTrue(1 <= len(points) <= 8)
                for y, xpos, value in points:
                    self.assertTrue(
                        0 <= y < 75 and 0 <= xpos < 80 and np.isfinite(value)
                    )
            outputs.append(result)
        self.assertEqual(outputs[0], outputs[1])
