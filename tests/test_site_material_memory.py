import unittest

import numpy as np

from normal_parts import site_material_memory as memory


class MaterialMemoryTests(unittest.TestCase):
    def test_votes_must_agree_at_same_location(self):
        maps = np.array([[2, 2, 2, 0], [2, 2, 0, 2], [2, 2, 0, 0], [2, 0, 0, 0]], "f")
        one, majority, unanimous = memory.agreement(maps)
        np.testing.assert_array_equal(one, maps[0])
        np.testing.assert_array_equal(majority, [2, 2, 0, 0])
        np.testing.assert_array_equal(unanimous, [2, 0, 0, 0])

    def test_references_are_local_to_region(self):
        bank = np.zeros((4, 4, 8, 2), "f")
        bank[:, :, 4:] = 10
        query = bank[:1].copy()
        query[0, 2, 2] = 10
        region = np.indices((4, 8))[1] < 4
        scores = memory.distances(bank, query, region[None])
        self.assertGreater(scores[0, 2, 2], 0)
        self.assertEqual(np.count_nonzero(scores), 1)

    def test_no_override_or_threshold_tie(self):
        values = np.zeros((3, 4, 4), "f")
        values[:, 1, 2] = [2, 1, 2]
        result = list(memory.inspect(((4, 4), [values] * 3), [True, False, False]))
        self.assertEqual(result[:2], [(None,) * 3] * 2)
        self.assertTrue(result[2][-1][1, 2])
        self.assertEqual(result[2][-1].sum(), 1)
        self.assertEqual(len(result[2]), len(memory.POLICIES) - 1)

    def test_too_few_training_images(self):
        prepared = np.ones((1, 2, 2)), None, None, np.zeros((3, 2, 2, 1)), None, 0, None
        self.assertIsNone(memory.fit(prepared))
