import unittest

import numpy as np

from normal_parts.constellation import chroma, discover, measurements, regions, register
from normal_parts.constellation_results import replace


class TestConstellation(unittest.TestCase):
    def test_unordered_biased_positions(self):
        points = [
            np.array([[2, 1], [25, 2]]),
            np.array([[25, 2], [2, 1]]),
            np.array([[10, 5], [29, 6]]),
        ]
        np.testing.assert_allclose(register(points), [[6, 3], [27, 4]])

    def test_regions_and_features(self):
        im = np.zeros((20, 40, 3), np.uint8)
        im[6:10, 6:10, 2] = 200
        im[6:10, 12:16, 1] = 150
        np.testing.assert_array_equal(chroma(im), im.max(2) - im.min(2))
        labels = regions(im.shape[:2], np.array([[10, 10], [30, 10]]))
        x, _, _ = measurements(im, 90, labels, 2)
        np.testing.assert_array_equal(x, [[32, 16, 2], [0, 0, 0]])
        self.assertIsNone(discover([im * 0] * 4))

    def test_replace(self):
        old = {"a": {"k": [100, 30, 50]}, "b": {}}
        r = {"a": {"images": {"k": [100, {"slots": [0, 0]}]}}, "b": None}
        detail = {"a": {"images": {"k": [100, {"absent_expanded": [25, 30]}]}}}
        self.assertEqual(replace(old, r, detail, "slots")["a"]["k"], [100, 25, 30])
        r["a"]["images"].clear()
        with self.assertRaises(ValueError):
            replace(old, r, detail, "slots")

    def test_inference(self):
        from unittest.mock import Mock

        from normal_parts.constellation import ConstellationInspector

        prior, detail, model = Mock(), Mock(), Mock()
        im = np.zeros((10, 20, 3))
        inspector = ConstellationInspector(prior, detail, model)
        mask = np.zeros(im.shape[:2], bool)
        model.options.return_value = {"joint": mask}
        detail.predict.return_value = {"absent_expanded": ~mask}
        self.assertTrue(inspector.predict(im).all())
        mask[0, 0] = True
        self.assertIs(inspector.predict(im), mask)
        self.assertIs(
            ConstellationInspector(prior, detail, None).predict(im),
            prior.predict.return_value,
        )

    def test_rotate_discovery(self):
        from scipy.spatial.distance import cdist

        train = np.zeros((12, 60, 90, 3), np.uint8)
        for i, im in enumerate(train):
            for x, y in [(10, 12), (40, 35), (71, 9)]:
                im[y : y + 6, x + i % 5 : x + i % 5 + 5, 1] = 200
        a, _ = discover(train)
        b, _ = discover(np.rot90(train, axes=(1, 2)))
        self.assertEqual(len(a), 3)
        back = np.stack([89 - b[:, 1], b[:, 0]], 1)
        self.assertLess(cdist(a, back).min(1).max(), 1e-8)
