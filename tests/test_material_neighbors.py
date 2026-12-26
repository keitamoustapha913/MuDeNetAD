import unittest

import numpy as np

from normal_parts.material_neighbors import context, select
from normal_parts.material_neighbors_results import SOURCES, compare


class TestNeighbors(unittest.TestCase):
    def test_hidden_area(self):
        x = np.ones((32, 32, 9), "f")
        x[15:18, 15:18] = 100
        np.testing.assert_allclose(context(x)[16, 16], 1)
        self.assertTrue((context(x)[10, 10] > 1).any())

    def test_hidden_area_at_border(self):
        x = np.ones((32, 32, 9), "f")
        x[:3, :3] = 100
        np.testing.assert_allclose(context(x)[1, 1], 1)

    def test_connected_support(self):
        x = np.zeros((20, 20), "f")
        x[2:5, 2:5] = 0.7
        x[3, 3] = 2
        x[10:12, 10:12] = 0.7
        self.assertEqual(select(x, 1, x.shape, 0.5).sum(), 9)

    def test_comparison(self):
        prior = {"x": [5, 1, 2]}
        record = {
            "limits": dict.fromkeys(SOURCES, 2.0),
            "images": {
                "x": [5, {"predicted_3_0.25": [3, 4], "predicted_3_0.5": [2, 3]}]
            },
        }
        rows = compare(prior, record)
        self.assertEqual(rows["smaller_predicted_3_0.25"], prior)
        self.assertEqual(rows["larger_predicted_3_0.25"]["x"], [5, 3, 4])
        record["images"]["x"][1]["predicted_3_0.5"] = [1, 4]
        with self.assertRaises(ValueError):
            compare(prior, record)

    def test_pixel_filter_intersects_both_types_of_evidence(self):
        from unittest.mock import Mock

        from normal_parts.material_neighbors import PixelCalibration

        image = np.zeros((4, 4, 3), "f")
        image[1] = 5
        base = Mock()
        mask = np.eye(4, dtype=bool)
        base.masks.return_value = {"candidate": mask}
        model = PixelCalibration(base, np.zeros_like(image), np.ones_like(image), 4.0)
        np.testing.assert_array_equal(
            model.masks(image)["candidate"], mask & (image[:, :, 0] > 0)
        )

    def test_normal_range_does_not_wrap_unsigned_values(self):
        from unittest.mock import Mock

        from normal_parts.material_neighbors import ObservedRange

        base = Mock()
        base.masks.return_value = {"m": np.array([[True, True, True, False]])}
        values = np.uint8([[[0], [20], [255], [240]]])
        model = ObservedRange(base, np.full_like(values, 20), np.full_like(values, 210))
        np.testing.assert_array_equal(
            model.masks(values)["m"], [[True, False, True, False]]
        )

    def test_existing_alarm_preserved(self):
        from unittest.mock import Mock

        from normal_parts.neighborhood_inspector import NeighborhoodInspector

        prior, local = Mock(), Mock()
        inspector = NeighborhoodInspector(prior, local)
        prior.predict.return_value = np.eye(2, dtype=bool)
        self.assertIs(inspector.predict(None), prior.predict.return_value)
        local.masks.assert_not_called()
        prior.predict.return_value = np.zeros((2, 2), bool)
        local.masks.return_value = {"predicted_3_0.25": np.ones((2, 2), bool)}
        self.assertTrue(inspector.predict(None).all())
