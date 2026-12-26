import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.island_segment import unmatched
from normal_parts.island_surplus import SurplusInspector, aspect, extra, refine
from normal_parts.island_surplus_results import compare


class TestSurplus(unittest.TestCase):
    def test_assignment_ignores_input_order(self):
        centers = np.array([[10, 10], [80, 10]])
        boxes = np.array(
            [[80, 12, 10, 10, 0], [10, 10, 12, 10, 0], [50, 20, 20, 20, 0]]
        )
        for sequence in (boxes, boxes[::-1]):
            np.testing.assert_array_equal(
                extra(sequence, centers, np.ones((2, 2))), boxes[2:]
            )
        self.assertFalse(extra(boxes[:2], centers, np.ones((2, 2))))
        self.assertEqual(aspect([0, 0, 9, 3, 45]), aspect([0, 0, 3, 9, -45]))

    def test_shape_does_not_spill_out_of_box(self):
        im = np.full((50, 50, 3), 255, np.uint8)
        mask = refine(im, [25, 25, 10, 10, 0], 10, 2)
        self.assertTrue(mask[25, 25])
        self.assertFalse(mask[:20].any())

    def test_neural_labels_keep_surplus(self):
        mask = np.zeros((40, 60), bool)
        mask[5:15, 5:15] = mask[5:15, 45:55] = mask[17:25, 27:35] = True
        labels, rows = unmatched(mask, np.array([[10, 10], [50, 10]]), np.ones((2, 2)))
        self.assertEqual(rows[0, 2], 64)
        self.assertEqual(labels[20, 30], rows[0, 3])

    def test_existing_warning_is_preserved_when_no_surplus(self):
        model = SurplusInspector(Mock(), Mock())
        model.surplus.masks.return_value = {}
        self.assertIs(model.predict(None), model.prior.predict.return_value)

    def test_cascade_must_match_first_available_scale(self):
        data = {
            "layout": [16, 20, 2],
            "limits": {"aspect": 0.5, "normal": 0, "half": 0, "third": 1},
            "images": {
                "a": [
                    5,
                    {"normal": [2, 4], "normal_box": [2, 4], "cascade_box": [2, 4]},
                ]
            },
        }
        prior = {"a": [5, 0, 0]}
        self.assertEqual(compare(prior, data)["cascade_box"]["a"], [5, 2, 4])
        data["images"]["a"][1]["cascade_box"] = [1, 4]
        with self.assertRaises(ValueError):
            compare(prior, data)

    def test_require_large_soft_mask_and_strong_evidence(self):
        from normal_parts.island_segment import prefer_segment

        self.assertTrue(prefer_segment(0, 21, 3, 10))
        self.assertFalse(prefer_segment(0, 20, 3, 10))
        self.assertFalse(prefer_segment(0, 21, 2, 10))
        self.assertFalse(prefer_segment(84, 21, 3, 10))
        self.assertTrue(prefer_segment(85, 21, 3, 10))

    def test_spatial_precedes_network(self):
        from normal_parts.island_segment_results import combine

        prior = {"x": [5, 0, 0]}
        shape = {
            "layout": [16, 20, 2],
            "limits": {"aspect": 0.5, "normal": 0, "half": 0, "third": 1},
            "images": {
                "x": [
                    5,
                    {
                        "normal": [3, 6],
                        "normal_box": [3, 6],
                        "cascade_box": [3, 6],
                        "normal_shape": [3, 5],
                        "cascade_shape": [3, 5],
                    },
                ]
            },
        }
        network = {
            "limits": {"soft": 0, "middle": 0, "strong": 0},
            "images": {"x": [5, {"soft": [2, 4], "strong": [1, 1], "core": [1, 1]}]},
        }
        self.assertEqual(combine(prior, shape, network)["selected"]["x"], [5, 3, 5])
        shape["images"]["x"][1].clear()
        self.assertEqual(combine(prior, shape, network)["selected"]["x"], [5, 2, 4])
        del network["images"]["x"][1]["core"]
        self.assertEqual(combine(prior, shape, network)["selected"], prior)
        network["images"]["x"][1]["core"] = [2, 2]
        with self.assertRaises(ValueError):
            combine(prior, shape, network)
