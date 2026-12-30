import unittest

import numpy as np

from normal_parts import site_edge_tensor as edge


class EdgeTensorTests(unittest.TestCase):
    def test_direction_is_learned(self):
        image = np.zeros((64, 64, 3), "B")
        image[:, 32:] = 200
        ref = edge.precision([image, image])
        self.assertLess(edge.score(image, ref)[16, 16], 1)
        self.assertGreater(edge.score(image.transpose(1, 0, 2), ref)[16, 16], 100)

    def test_neither_calibration_fold_can_trigger(self):
        values = np.random.default_rng(42).random((7, 13, 16)).astype("f")
        values[0, 2, 2] = 100
        global_limit, local = edge.limits(values)
        self.assertEqual(global_limit, 100)
        self.assertTrue(np.all(values <= local + 1e-5))

    def test_only_peak_component_survives(self):
        field = np.zeros((12, 12), "f")
        field[1, 1] = 1
        self.assertIsNone(edge.outline(field, field.shape))
        field[9, 9] = 2
        mask = edge.outline(field, field.shape)
        self.assertEqual(mask.sum(), 1)
        self.assertTrue(mask[9, 9])
