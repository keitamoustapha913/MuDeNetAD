import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.site_joint import candidate, outline, select
from normal_parts.site_joint_results import apply


class JointTest(unittest.TestCase):
    def setUp(self):
        self.body = [(20, 25, 18, 24, 0), (80, 25, 18, 24, 0)]
        self.color = [(18, 15, 7, 19), (76, 15, 7, 19)]
        self.im = np.zeros((50, 100, 3), np.uint8)
        self.model = (
            None,
            None,
            None,
            np.array([0.2, 0.8]),
            np.array([0.1, 0.1]),
            np.array([[[0.2, 16, 24, 19], [0.8, 16, 24, 19]]]),
            np.array([[18, 20, 24]]),
        )

    def check_body(self):
        with (
            patch("normal_parts.site_joint.boxes", return_value=self.body),
            patch("normal_parts.site_joint.ends", return_value=self.color),
        ):
            return candidate(self.im, (100, 0), self.model)

    def test_inventory(self):
        self.assertIsNone(self.check_body())
        self.body.insert(1, (50, 25, 17, 18, 0))
        self.assertEqual(self.check_body(), ("extra", self.body[1]))
        self.body.pop()
        self.assertIsNone(self.check_body())

    def test_missing_color(self):
        self.color.pop()
        self.assertEqual(self.check_body(), ("bare", self.body[-1]))

    def test_allow_normal_range(self):
        self.color[0] = (18, 15, 7, 22)
        self.assertIsNone(self.check_body())
        self.color[0] = (18, 15, 7, 23)
        self.assertEqual(self.check_body(), ("length", self.body[0]))

    def test_oriented_shape(self):
        m = outline((60, 60), (30, 30, 30, 8, 90))
        self.assertTrue(m[20, 30])
        self.assertFalse(m[30, 20])

    def test_small_warning(self):
        self.assertIsNone(select("small", 20, [10]))
        self.assertEqual(select("small", 21, [10]), 0)
        self.assertEqual(select("extra", 0, [12, 0], 1), 0)

    def test_preserve_nonparticipants(self):
        rows = {"a": {"x": [90, 15, 25]}, "b": {"z": [10, 0, 0]}}
        data = {"a": {"42": {"x": ["small", [10, 11]]}}, "b": None}
        out = apply(rows, data, "42")
        self.assertEqual(out["a"]["x"], [90, 10, 11])
        self.assertEqual(out["b"], rows["b"])
        self.assertEqual(rows["a"]["x"], [90, 15, 25])
