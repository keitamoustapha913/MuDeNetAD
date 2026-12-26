import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.interior_memory import InteriorMemory, describe, region
from normal_parts.interior_memory_results import compare


class InteriorTest(unittest.TestCase):
    def setUp(self):
        self.detector = Mock()
        self.detector.locate.return_value = (
            np.array([[24.0, 24.0], [1.0, 1.0]]),
            np.ones(2),
        )
        self.image = np.zeros((48, 48, 3), np.uint8)

    def test_features_and_support(self):
        x = describe(self.image)
        self.assertEqual(x.shape, (12, 12, 15))
        self.assertTrue(np.isfinite(x).all())
        area = region(self.detector, self.image, 16, (12, 12))
        self.assertTrue(area[6, 6])
        self.assertFalse(area[0, 0])

    def test_empty_support(self):
        model = InteriorMemory(
            self.detector, 16, 1, Mock(), {}, np.zeros((12, 12), bool)
        )
        self.assertFalse(model.fields(self.image).any())
        model.index.knnSearch.assert_not_called()

    def test_isolated_distance(self):
        def distances(features, *args, **kwargs):
            d = np.zeros((len(features), 3), np.float32)
            d[len(features) // 2] = 1
            return None, d

        index = Mock()
        index.knnSearch.side_effect = distances
        model = InteriorMemory(self.detector, 16, 1, index, {})
        self.assertTrue(model.fields(self.image).any())
        model.robust = True
        self.assertFalse(model.fields(self.image).any())

    def test_fallback_only(self):
        prior = {
            "good/1": [0, 0, 1],
            "logical_anomalies/1": [10, 7, 9],
            "structural_anomalies/1": [4, 0, 0],
        }
        name = "0.95_7_0.5"
        stage = {
            "limits": {"0.95": [1, 2, 3], "1.0": [4, 5, 6]},
            "images": {
                k: [t, {name: [min(4, t), 4]}] for k, (t, h, p) in prior.items()
            },
        }
        rows = compare(prior, stage)
        self.assertEqual(
            rows["before"]["logical_anomalies"], rows[name]["logical_anomalies"]
        )
        self.assertEqual(rows[name]["structural_anomalies"]["misses"], 0)
        del stage["images"]["good/1"]
        with self.assertRaises(ValueError):
            compare(prior, stage)

    def test_existing_warning_takes_priority(self):
        from normal_parts.interior_memory import MemoryInspector

        prior = Mock()
        memory = Mock()
        prior.predict.return_value = np.ones((48, 48), bool)
        model = MemoryInspector(prior, memory)
        self.assertIs(model.predict(self.image), prior.predict.return_value)
        memory.masks.assert_not_called()
        prior.predict.return_value[:] = False
        candidate = np.eye(48, dtype=bool)
        memory.masks.return_value = {"0.95_7_0.5": candidate}
        self.assertIs(model.predict(self.image), candidate)
