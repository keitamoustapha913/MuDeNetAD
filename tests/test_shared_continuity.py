import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.shared_continuity import (
    Continuity,
    ContinuityReview,
    choose,
    clean,
    render,
    ridge,
    vals,
)


class ContinuityTests(unittest.TestCase):
    def setUp(self):
        self.boxes = np.array([[20, 40], [220, 40]])
        self.im = np.zeros((80, 240, 3), "B")
        self.im[35:45, 40:200, 0] = 100

    def test_normal_and_color_scale(self):
        for im in [self.im, self.im // 2]:
            path = ridge(im, self.boxes, 40)
            np.testing.assert_array_equal(vals(path, 10), 0)

    def test_no_evidence(self):
        self.assertIsNone(Continuity.learn([], [], 1))
        self.assertIsNone(ridge(self.im * 0, self.boxes, 40))
        self.assertIsNone(ridge(self.im, self.boxes[::-1], 40))

    def test_remote_pixel(self):
        self.im[2, 110, 0] = 100
        path = ridge(self.im, self.boxes, 40)
        self.assertEqual(path[2][70], 11)
        self.assertEqual(clean(path, 10)[1][70], 10)

    def test_bridge(self):
        self.im[:, 100:140] = 0
        path = ridge(self.im, self.boxes, 40)
        left, mask, jump = render(path, 10, np.arange(60, 100))
        self.assertEqual(jump, 0)
        self.assertTrue(mask[35:45, 100 - left : 140 - left].all())
        self.assertFalse(mask[:30].any())
        self.assertIsNone(render(path, 10, [60, 100]))
        self.assertIsNone(render(path, 10, [15, 16]))

    def test_preserve(self):
        a = {"range": 1, "neural": 2}
        self.assertEqual(choose(0, a), "range")
        self.assertIsNone(choose(1, a))
        a["range_replace"] = 3
        self.assertEqual(choose(1, a), "range_replace")
        self.assertIsNone(choose(1, a, "empty"))
        self.assertIsNone(choose(1, a, "neural"))

    def test_inference_without_control(self):
        prior = Mock()
        prior.predict.return_value = np.zeros(self.im.shape[:2], bool)
        model = Continuity()
        model.layout = (0, 1, 2)
        model.turn = 0
        model.width = 40
        model.d = 10
        model.bounds = np.array([[-0.2, -0.5], [0.2, 0.1]])
        model.net = None
        stack = ContinuityReview(prior, model)
        with patch("normal_parts.shared_continuity.supports", return_value=self.boxes):
            self.assertFalse(stack.predict(self.im).any())
            self.im[:, 100:140] = 0
            self.assertTrue(stack.predict(self.im)[40, 120])
