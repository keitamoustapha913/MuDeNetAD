import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.imprint import Imprint, ImprintInspector, Recheck, decision
from normal_parts.imprint_results import inspect


class TestImprint(unittest.TestCase):
    def test_find_and_project_shifted_detail(self):
        kernel = np.random.default_rng(42).normal(size=(12, 13)).astype("f")
        model = Imprint(np.array([28, 12]), kernel, 10)
        image = np.zeros((48, 64), "f")
        image[10:22, 32:45] = kernel
        score, point = model.locate(image)
        self.assertGreater(score, 0.99)
        self.assertEqual(point, (32, 10))
        np.testing.assert_array_equal(
            model.sample(image, model.transform(image, point)), kernel
        )

    def test_local_defect_returns_to_camera_coordinates(self):
        model = Recheck(np.zeros((1, 1)), [], {"0": [0.8, 10, 1]})
        field = np.zeros((12, 13), "f")
        field[3:7, 5:9] = 20
        field[0, 0] = 4
        model.measure = Mock(
            return_value=[(0.9, np.float32([[1, 0, 20], [0, 1, 6]]), field, 0.2)]
        )
        ratios, mask = model.predict(np.zeros((40, 60, 3), np.uint8))
        self.assertEqual(ratios[0][1], 2)
        self.assertEqual(mask.sum(), 16)
        self.assertTrue(mask[9:13, 25:29].all())

    def test_respect_displacement_and_context(self):
        ok = [[1.1, 0.5, 0.5]]
        self.assertEqual(decision(ok, 800, 0, 800, False), "surface")
        for r, component, protected in (
            (ok, 800, True),
            (ok, 700, False),
            ([[1.1, 0.5, 1.1]], 800, False),
        ):
            self.assertEqual(decision(r, 800, 0, component, protected), "previous")
        self.assertEqual(decision([[0.2, 5, 0.3]], 800, 30, 800, False), "previous")
        self.assertEqual(decision([[0.8, 5, 0.3]], 800, 30, 800, False), "local")

    def test_stricter_empty_prediction_threshold(self):
        self.assertEqual(decision([[0.8, 2, 0.3]], 0, 25, 0, False), "previous")
        self.assertEqual(decision([[0.8, 2.1, 0.3]], 0, 25, 0, False), "local")
        prior = Mock()
        inspector = ImprintInspector(prior, None, None)
        self.assertIs(inspector.predict(None), prior.predict.return_value)

    def test_validate_evidence(self):
        prior = {"a": [10, 2, 12]}
        record = {
            "limits": {"0": [0.5, 20, 1]},
            "images": {"a": [10, [[1.0, 2.0, 0.3]], 4, 7]},
        }
        inspect(record, prior)
        with self.assertRaises(ValueError):
            inspect(record, {})
        for row in ([1.0, 0.8, 0.3], [1.0, 2.0, -1], [1.0, np.nan, 0.5]):
            record["images"]["a"][1] = [row]
            with self.assertRaises(ValueError):
                inspect(record, prior)
