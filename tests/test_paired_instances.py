import unittest

import numpy as np

from normal_parts.paired_instances import boxes, infer, instances, measure, reference
from normal_parts.paired_instances_results import extend


class PairedInstances(unittest.TestCase):
    def setUp(self):
        self.im = np.zeros((160, 320, 3), np.uint8)
        self.im[30:76, 23:79] = [60, 70, 200]
        self.im[45:91, 222:278] = [60, 70, 200]
        self.row = measure(self.im, boxes(self.im, 40))
        self.ref = reference([self.row])

    def test_loss_of_color_preserves_extent(self):
        self.im[30:76, 23:79] = 120
        parts = measure(self.im, boxes(self.im, 40))
        basic, full = infer(parts, self.ref)
        np.testing.assert_array_equal(basic, self.row[0][2])
        np.testing.assert_array_equal(basic, full)

    def test_extra_instance(self):
        self.im[10:55, 120:164] = 180
        parts = measure(self.im, boxes(self.im, 40))
        basic, full = infer(parts, self.ref)
        self.assertFalse(basic.any())
        self.assertTrue(full[50, 280])
        self.assertFalse(full[90, 75])
        self.assertIsNone(reference([parts]))

    def test_incomplete_pair(self):
        self.assertFalse(any(m.any() for m in infer(self.row[:1], self.ref)))
        self.assertFalse(any(m.any() for m in infer(self.row, self.ref)))

    def test_instances(self):
        prob = np.zeros((80, 160), np.float32)
        prob[10:35, 20:48] = 0.9
        prob[20:45, 100:130] = 0.9
        prob[60:62, 70:72] = 0.95
        parts = instances(prob)
        self.assertEqual(len(parts), 2)
        self.assertLess(parts[0][0], parts[1][0])
        self.assertEqual(parts[0][2].shape, (320, 640))

    def test_replay(self):
        record = {
            "rate": 1,
            "turn": 0,
            "cut": 42,
            "references": [self.ref] * 2,
            "images": {"k": [80, [[60, 90], [0, 0], [70, 88]]]},
        }
        base = {"k": (80, [[30, 150]])}
        self.assertEqual(
            extend(base, record)["k"][1],
            [[30, 150], [60, 90], [30, 150], [70, 88], [70, 88]],
        )
        record["images"]["k"][1][0] = [0, 0]
        self.assertEqual(extend(base, record)["k"][1][-1], [30, 150])
        record["images"]["k"][1][1] = [43, 90]
        with self.assertRaises(ValueError):
            extend(base, record)
