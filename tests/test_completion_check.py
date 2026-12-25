import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.completion_check import CompletionCheck


class CompletionTests(unittest.TestCase):
    def setUp(self):
        self.body = np.zeros((112, 112), "f")
        self.body[35:48, 26:80] = 1
        self.model = Mock(regions=[(0, 0, 112)])
        self.surface = Mock()
        self.thin = np.zeros_like(self.body, bool)
        self.thin[35, 26:80] = True
        self.patch = patch(
            "normal_parts.completion_check.bodies", return_value=[self.body]
        )
        self.measure = self.patch.start()
        self.addCleanup(self.patch.stop)
        self.check = CompletionCheck.learn(self.model, [None])

    def test_confirmed_deficit_never_disputed(self):
        self.measure.return_value = [self.body * 0.9]
        self.assertFalse(self.check.disputed(None, self.thin))
        self.assertEqual(
            self.check.resolve(None, self.thin, self.surface)[1], ["zone_completion"]
        )
        self.surface.predict.assert_not_called()

    def test_thick_region_does_not_depend_on_color(self):
        self.assertFalse(self.check.disputed(None, self.body > 0))
        self.assertTrue(self.check.disputed(None, self.thin))

    def test_independent_surface_replaces_edge(self):
        self.surface.predict.return_value = self.body > 0
        mask, events = self.check.resolve(None, self.thin, self.surface)
        self.assertEqual(events, ["zone_damage"])
        np.testing.assert_array_equal(mask, self.body > 0)
        self.surface.predict.return_value = None
        mask, events = self.check.resolve(None, self.thin, self.surface)
        self.assertFalse(mask.any())
        self.assertEqual(events, [])

    def test_absent_calibration_or_surface_preserves_fallback(self):
        self.assertIsNone(CompletionCheck.learn(self.model, []))
        self.assertEqual(
            self.check.resolve(None, self.thin, None)[1], ["zone_completion"]
        )
