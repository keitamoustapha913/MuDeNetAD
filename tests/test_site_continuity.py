import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.site_continuity import Continuity, deviations


class TestContinuity(unittest.TestCase):
    def setUp(self):
        self.im = np.zeros((80, 200, 3), "B")
        self.im[38:43, 28:172, 2] = 255
        self.mask = np.zeros(self.im.shape[:2], bool)
        self.mask[30:50, 55:90] = True
        self.bridge = SimpleNamespace(
            width=5, cut=100, orient=lambda im: im, options=lambda im: {}
        )
        color = SimpleNamespace(limits={"peaks": [1]}, fields=lambda im: [np.zeros(1)])
        self.check = Continuity(self.bridge, color, np.ones(2))
        p = patch(
            "normal_parts.site_continuity.ends",
            return_value=[(8, 20, 20, 40), (172, 20, 20, 40)],
        )
        self.boxes = p.start()
        self.addCleanup(p.stop)

    def test_intact_link_and_support_override(self):
        np.testing.assert_array_equal(deviations(self.im, self.bridge), [0, 0])
        loose, safe = self.check.options(self.im, self.mask, np.zeros_like(self.mask))
        self.assertFalse(loose.any())
        self.assertIs(safe, self.mask)
        self.assertFalse(
            self.check.options(self.im, self.mask, self.mask.copy())[-1].any()
        )

    def test_break_retains_warning(self):
        self.im[:, 90:110] = 0
        self.assertIs(self.check.options(self.im, self.mask, self.mask)[-1], self.mask)

    def test_unusual_color_or_relation(self):
        self.check.color.fields = lambda im: [np.array([2])]
        self.assertIs(self.check.options(self.im, self.mask, self.mask)[-1], self.mask)
        self.check.color.fields = lambda im: [np.array([0])]
        self.bridge.options = lambda im: {"missing": self.mask}
        self.assertIs(self.check.options(self.im, self.mask, self.mask)[-1], self.mask)

    def test_no_pair_or_small_warning(self):
        tiny = self.mask.copy()
        tiny[:, 60:] = False
        self.assertIs(self.check.options(self.im, tiny, tiny)[-1], tiny)
        self.boxes.return_value = []
        self.assertIsNone(deviations(self.im, self.bridge))
        self.assertIs(self.check.options(self.im, self.mask, self.mask)[-1], self.mask)
        self.assertIsNone(Continuity.learn(None, [self.im], [self.im]))
