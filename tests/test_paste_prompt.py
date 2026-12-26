import unittest

import numpy as np

from normal_parts.paste_prompt import example
from normal_parts.paste_prompt_results import replay


class PastePromptTests(unittest.TestCase):
    def test_synthetic_examples(self):
        image = np.zeros((160, 160, 3), np.uint8)
        tile = np.zeros((112, 112, 4), np.uint8)
        tile[40:70, 44:65] = 255
        x, y = example(image, tile, np.random.default_rng(42))
        self.assertEqual(x.shape, (80, 80, 4))
        self.assertTrue(y.any())
        self.assertTrue((y != (x[..., 3] > 0)).any())
        np.testing.assert_array_equal(
            x, example(image, tile, np.random.default_rng(42))[0]
        )

    def test_trim_growth_and_disjoint(self):
        old = {"a": [10, 7, 9]}
        options = {k: [[10, 8, 9], [10, 6, 6]] for k in ("0.25", "0.5", "0.75", "0.9")}
        options["0.9"] = [[10, 0, 1], [10, 0, 0]]
        result = replay(old, {"a": options})
        self.assertEqual(result["trim_0.5"]["a"], [10, 6, 6])
        self.assertEqual(result["grow_0.5"]["a"], [10, 9, 12])
        self.assertEqual(result["replace_0.9"], old)
