import unittest

import numpy as np

from normal_parts.withheld_object import prompt
from normal_parts.withheld_results import replay


class WithheldTests(unittest.TestCase):
    def test_only_the_inventory_changes(self):
        image = np.arange(12, dtype="uint8").reshape(2, 3, 2)
        ids = np.array([[0, 1, 1], [0, 2, 2]])
        full, blank = prompt(image, ids)
        partial, truth = prompt(image, ids, 1)
        np.testing.assert_array_equal(full[:, :, :2], partial[:, :, :2])
        np.testing.assert_array_equal(partial[:, :, 2] > 0, ids == 2)
        np.testing.assert_array_equal(truth, ids == 1)
        self.assertFalse(blank.any())

    def test_count_recovered_and_shared_pixels(self):
        old = {"a": [10, 0, 0], "b": [10, 4, 5]}
        record = {
            "held": [[1.0, 2.0, [12, 6, 8]]] * 60,
            "changes": {
                "a": [2, [10, 7, 9], [10, 0, 0]],
                "b": [3, [10, 6, 7], [10, 3, 3]],
            },
        }
        control, variants = replay(old, record)
        self.assertEqual(control["detected"], 60)
        self.assertEqual(control["mean"], 60)
        self.assertEqual(variants["half"]["b"], [10, 7, 9])
        self.assertEqual(variants["silent"]["b"], old["b"])
        self.assertEqual(variants["silent"]["a"], [10, 7, 9])
        record["changes"]["b"][0] = 1
        with self.assertRaises(ValueError):
            replay(old, record)
