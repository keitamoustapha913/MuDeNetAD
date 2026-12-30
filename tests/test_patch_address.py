import unittest

import numpy as np

from normal_parts.patch_address import PatchMemory, codes, coordinates, outlines
from normal_parts.patch_address_results import compare


class TestPatchAddress(unittest.TestCase):
    def test_swap_breaks_position_only(self):
        image = np.zeros((96, 192, 3), "B")
        image[:, :96] = 255
        reference = codes(image)
        swap = codes(image[:, ::-1])
        local = PatchMemory([reference])
        self.assertEqual(local.score(reference).max(), 0)
        self.assertGreater(local.score(swap)[8, 4], 0)
        self.assertEqual(PatchMemory([reference], False).score(swap)[8, 4], 0)
        self.assertEqual(local.score(reference).max(), 0)
        np.testing.assert_array_equal(
            coordinates(reference[[0, -1], [0, -1]]),
            [[21, 21, 21, 0, 0], [0, 0, 0, 7, 3]],
        )

    def test_no_learning_from_queries(self):
        a = codes(np.zeros((48, 48, 3), "B"))
        memory = PatchMemory([a])
        b = a + 2
        memory.score(a + 1)
        np.testing.assert_array_equal(memory.score(b), 4)

    def test_limits(self):
        with self.assertRaises(ValueError):
            PatchMemory([])
        with self.assertRaises(ValueError):
            codes(np.zeros((1, 769, 3), "B"))

    def test_nested_masks_on_input_grid(self):
        values = np.zeros((11, 13), "f")
        values[6, 8] = 8
        tight, wide = outlines(values, (43, 51))
        self.assertTrue(tight[24, 32])
        self.assertEqual(wide.shape, (43, 51))
        self.assertTrue(np.all(~tight | wide))
        self.assertGreater(wide.sum(), tight.sum())

    def test_existing_predictions_take_precedence(self):
        base = {"a": (8, [[0, 0], [3, 4]]), "b": (8, [[0, 0]])}
        spatial = {"limit": 2, "images": {k: [3, 8, [[4, 4], [5, 7]]] for k in base}}
        record = {"spatial": spatial, "color": {"limit": 0, "images": {}}}
        rows = compare(base, record)
        self.assertEqual(rows["a"][1], [[3, 4]] * 6)
        self.assertEqual(rows["b"][1], [[0, 0]] * 3 + [[4, 4], [5, 7], [5, 7]])
        spatial["limit"] = 1
        spatial["images"]["b"][0] = 1.9
        self.assertEqual(compare(base, record)["b"][1][-1], [0, 0])
        spatial["images"]["b"][0] = 1
        with self.assertRaises(ValueError):
            compare(base, record)
