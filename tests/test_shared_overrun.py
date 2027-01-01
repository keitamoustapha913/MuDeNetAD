import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.shared_overrun import Overrun, tips


class OverrunTest(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((200, 400, 3), "B")
        self.color = np.array([60.0, 200.0, 250.0])
        self.centers = np.array([[80.0, 100.0], [320.0, 100.0]])
        self.conduit = SimpleNamespace(
            colors=self.color[None],
            pair=None,
            limit=20,
            radius=6,
            terminal=np.array([[20, -4], [42, -4], [42, 4], [20, 4]]),
        )
        self.image[110:120, 50:150] = self.color * 0.6
        self.image[110:120, 150:290] = self.color
        self.prior = np.zeros(self.image.shape[:2], bool)

    @patch("normal_parts.shared_overrun.observe")
    def test_shadow_and_partner(self, observe):
        observe.return_value = (self.color, 1, self.centers)
        model = Overrun(self.conduit, 10, 30, -1.0)
        options = model.options(self.image, self.prior)
        self.assertIs(options["direct"], self.prior)
        self.assertTrue(options["visible"][115, 60])
        self.assertFalse(options["visible"][115, 43])
        self.assertTrue(options["complete"][115, 43])
        self.assertFalse(options["complete"][115, 245])
        self.assertFalse(self.prior.any())

    @patch("normal_parts.shared_overrun.observe")
    def test_partner_order(self, observe):
        observe.return_value = (self.color, 1, self.centers)
        model = Overrun(self.conduit, 10, 30, -1.0)
        first = model.options(self.image, self.prior)["complete"]
        observe.return_value = (self.color, 1, self.centers[::-1])
        np.testing.assert_array_equal(
            first, model.options(self.image, self.prior)["complete"]
        )

    @patch("normal_parts.shared_overrun.observe")
    def test_missing_and_unknown_color(self, observe):
        observe.return_value = None
        self.assertIsNone(tips(self.image, self.conduit))
        observe.return_value = (self.color[::-1], 1, self.centers)
        self.assertIsNone(tips(self.image, self.conduit))

    @patch("normal_parts.shared_overrun.tips")
    def test_fit_and_one_sided_requirement(self, detect):
        a = SimpleNamespace(start=22, offset=15)
        b = SimpleNamespace(start=30, offset=-15)
        detect.return_value = [a, b]
        model = Overrun.learn(self.conduit, [self.image], [self.image])
        self.assertEqual(model.limit, 16)
        self.assertEqual(model.slope, -1)
        self.assertEqual(model.typical, 26)
        a.start = b.start = -10
        self.assertIs(model.options(self.image, self.prior)["complete"], self.prior)

    def test_no_calibration(self):
        self.assertIsNone(Overrun.learn(self.conduit, [], []))
        self.assertIsNone(Overrun.learn(None, [], []))
