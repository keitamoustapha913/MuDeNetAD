import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.edge_presence import EdgeDetector, EdgePresence, render, support
from normal_parts.edge_presence_results import audit


class EdgeTests(unittest.TestCase):
    def setUp(self):
        self.lines = np.float32([[[2, 6], [24, 6]], [[2, 20], [24, 20]]])
        self.freq = render((28, 28), [self.lines[:1]]).astype(float)
        self.model = EdgePresence(None, None, self.freq, None, np.array([[5.0, 3.0]]))

    def test_reverse_preserves_support(self):
        np.testing.assert_array_equal(support(self.lines[:, ::-1], self.freq), [1, 0])

    def test_agreement_must_be_on_same_segment(self):
        sample = (0, self.lines, np.array([8.0, 4.0]), np.eye(2, dtype=bool))
        with patch.object(self.model, "groups", return_value=[sample]):
            masks = self.model.masks(np.zeros((28, 28, 3)))
        self.assertTrue(masks["color"][6, 12])
        self.assertTrue(masks["count"][20, 12])
        self.assertFalse(masks["count_joint"].any())

    def test_familiar_boundary_suppressed(self):
        sample = (0, self.lines, np.array([8.0, 8.0]), np.eye(2, dtype=bool))
        with patch.object(self.model, "groups", return_value=[sample]):
            masks = self.model.masks(np.zeros((28, 28, 3)))
        self.assertTrue(masks["count_joint"][20, 12])
        self.assertFalse(masks["count_joint"][6, 12])

    def test_preserve_nonempty_masks(self):
        detector = EdgeDetector(Mock(), Mock())
        detector.prior.predict.return_value = self.freq > 0
        self.assertIs(detector.predict(None), detector.prior.predict.return_value)
        detector.model.masks.assert_not_called()

    def test_invalid_joint_pixels(self):
        rows = {"a": [10, 0, 0]}
        for counts in [[10, 6, 6], [10, 4, 7]]:
            with self.assertRaises(ValueError):
                audit(
                    rows,
                    {
                        "images": {
                            "a": [
                                10,
                                {
                                    "count_joint": counts,
                                    "color": [10, 5, 7],
                                    "count": [10, 7, 10],
                                },
                            ]
                        }
                    },
                )
