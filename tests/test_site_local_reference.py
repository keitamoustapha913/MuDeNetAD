import unittest

import numpy as np

from normal_parts import site_local_reference as reference


class LocalReferenceTests(unittest.TestCase):
    def test_patch_choice_is_limited_to_retrieved_photos(self):
        train = np.array([[[0], [1]], [[2], [0]], [[0], [10]]], dtype="f")
        query = np.array([[[0], [0]]], dtype="f")
        nearest, local = reference.distances(train, query, k=2)
        np.testing.assert_array_equal(nearest, [[0, 1]])
        np.testing.assert_array_equal(local, [[0, 0]])
        np.testing.assert_array_equal(
            reference.distances(train, query, k=1)[1], nearest
        )
        with self.assertRaises(ValueError):
            reference.distances(train, query, k=4)

    def test_calibration_excludes_other_queries(self):
        mask = np.ones((3, 32, 32), bool)
        mask[-1] = False
        err = np.array([1.0, 1.0, 1.0, 2.0, 1000.0])
        local = np.zeros((5, 1024), dtype="f")
        local[:, 0] = 5
        pred = reference.compare(mask, err, local, local, 2)
        self.assertEqual(pred.shape, (3, len(reference.POLICIES), 32, 32))
        self.assertFalse((pred & ~mask[:, None]).any())
        np.testing.assert_array_equal(pred[:, 0], mask)
        self.assertEqual(pred[0, 3].sum(), 1)
        self.assertEqual(pred[1, 3].sum(), 1024)
        self.assertEqual(pred[1, 1].sum(), 1)
        single = reference.compare(mask[:1], err[:3], local[:3], local[:3], 2)
        np.testing.assert_array_equal(pred[:1], single)
        with self.assertRaises(ValueError):
            reference.compare(mask, err, local, local, 1)
