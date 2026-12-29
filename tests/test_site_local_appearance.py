import unittest

import numpy as np

from normal_parts import site_local_appearance as local


class LocalAppearanceTest(unittest.TestCase):
    def test_constant_surface_and_local_change(self):
        image = np.full((64, 80, 3), 120, "B")
        model = local.fit([image] * 9)
        normal = local.score(image, model)
        limits = local.calibrate([normal, normal])
        self.assertFalse(local.predict(normal, *limits, image.shape[:2]).any())
        changed = image.copy()
        changed[20:40, 20:40, 1] = 15
        mask = local.predict(local.score(changed, model), *limits, image.shape[:2])
        self.assertTrue(mask[30, 30])
        self.assertFalse(mask[0, 0])

    def test_rejects_small_islands_even_if_bright(self):
        field = np.zeros((8, 8))
        field[0, 0] = 100
        field[5:7, 5:7] = 2
        mask = local.predict(field, 1, 1, field.shape)
        np.testing.assert_array_equal(mask, field == 2)

    def test_keeps_previous_prediction_and_counts_healthy_alarm(self):
        image = np.zeros((32, 32, 3), "B")
        model = local.fit([image])
        rows = np.array([[[0, 0, 0], [5, 0, 0]]])
        updated = local.supplement(
            rows,
            [1],
            [image + 50],
            model,
            (1, 0),
            lambda p, shape: np.zeros(shape, bool),
        )
        np.testing.assert_array_equal(updated, [[[1024, 0, 0], [5, 0, 0]]])
        self.assertEqual(rows[0, 0, 0], 0)
