import unittest

import numpy as np

from normal_parts.mobile_chroma import evidence, hull, patch, project, votes
from normal_parts.mobile_chroma_results import extend


class ChromaTests(unittest.TestCase):
    def test_channel_symmetry(self):
        image = np.zeros((55, 65, 3), "B")
        image[10:20, 10:20] = [120, 130, 165]
        for j in range(3):
            rotated = np.roll(image, j, axis=-1)
            score, mask = evidence(rotated, 110, np.zeros(15))
            self.assertAlmostEqual(score, 130 / 30)
            self.assertEqual(mask.sum(), 100)
            self.assertFalse(votes(rotated, 160).any())

    def test_project_aligned_pixels(self):
        image = np.zeros((200, 200), "B")
        p = np.array([100, 100])
        for d in (np.array([1, 0]), np.array([0, -1]), np.array([-1, 0])):
            image.fill(0)
            x, y = p + 40 * d
            image[y, x] = 1
            m = patch(image, p, d, 45) > 0
            self.assertTrue(m[27, 34])
            np.testing.assert_array_equal(project(m, image.shape, p, d, 45), image > 0)

    def test_enclosure(self):
        m = np.zeros((8, 8), bool)
        self.assertFalse(hull(m).any())
        m[0, 0] = m[0, 6] = m[6, 0] = True
        self.assertTrue(hull(m)[2, 2])
        self.assertFalse(hull(m)[7, 7])

    def test_match_seed_and_retain_nonempty(self):
        record = {
            "samples": 30,
            "limit": 1,
            "images": {"a": [2, 10, [[2, 4], [3, 5], [4, 6], [5, 7]]]},
        }
        for seed, n in ((42, 3), (7, 4)):
            self.assertEqual(
                extend({"a": (10, [[0, 0]])}, record, seed)["a"][1][2][0], n
            )
            self.assertEqual(
                extend({"a": (10, [[0, 3]])}, record, seed)["a"][1], [[0, 3]] * 4
            )
        record["images"]["a"][2][-1] = [1, 8]
        with self.assertRaises(ValueError):
            extend({"a": (10, [[0, 0]])}, record, 42)
