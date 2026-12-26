import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.shift_probe import compare
from normal_parts.shift_results import normal_rates, stability, validate


class ShiftTest(unittest.TestCase):
    def test_inverse_and_lost_border(self):
        image = np.zeros((20, 30, 3), np.uint8)
        image[3:7, 9:13] = 255
        model = Mock()
        model.predict.side_effect = lambda im: im[:, :, 0] > 0
        self.assertEqual(compare(model, image, model.predict(image)), [16, 16, 16])
        image[0, 10] = 255
        image[5, -1] = 255
        self.assertEqual(compare(model, image, model.predict(image)), [18, 16, 16])

    def test_measures(self):
        rows = [[0, 0, 0], [1, 2, 1], [1, 1, 1]]
        np.testing.assert_array_equal(normal_rates(rows), [2, 2, 2, 3, 1])
        self.assertEqual(stability(rows[0]), 1)
        self.assertEqual(stability(rows[1]), 2 / 3)
        with self.assertRaises(ValueError):
            validate([0, 2, 1])

    def test_weights_do_not_use_annotations(self):
        from normal_parts.shift_results import SEEDS, weights

        data = {
            str(s): {
                "normal": [[0, 0, 0]] * 60,
                "images": {"k": [1, 1, int(i % 2 == 0)]},
            }
            for i, s in enumerate(SEEDS)
        }
        a = weights(data, {"k": [[0, 4095], [1, 1], [0, 0]]})[1]
        b = weights(data, {"k": [[0, 4095], [0, 0], [1, 1]]})[1]
        for name in a:
            np.testing.assert_array_equal(a[name]["k"], b[name]["k"])
        self.assertGreater(a["local"]["k"][0], a["local"]["k"][1])
