import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.site_tip import CHECKS, evidence, select


class TipTests(unittest.TestCase):
    def test_select(self):
        opts = {CHECKS[1]: 12, CHECKS[0]: 5}
        self.assertEqual(select(opts, 0, 10), CHECKS[0])
        self.assertEqual(select(opts, 11, 10), CHECKS[0])
        self.assertIsNone(select(opts, 10, 10))
        self.assertIsNone(select(opts, 11, 10, "blank"))
        self.assertIsNone(select({}, 11, 10))
        self.assertIsNone(select(None, 11, 10, "clear"))

    @patch("normal_parts.site_tip.components")
    def test_inventory_and_divider(self, components):
        model, frame = Mock(), Mock()
        frame.geometry.scan.return_value = (np.zeros(1), None)
        centers = np.array([[0, 0], [20, 20]])
        fit = model, frame, centers, 100
        stats = np.zeros((2, 5))
        stats[:, 4] = 100
        components.return_value = None, stats, centers.copy()
        frame.flags.return_value = np.array([True])
        self.assertIsNone(evidence(fit, None))
        frame.flags.return_value = np.array([False])
        self.assertIs(evidence(fit, None), model.masks.return_value)
        stats[0, 4] = 65
        self.assertIsNone(evidence(fit, None))
        stats[0, 4] = 100
        components.return_value[2][0] = centers[1]
        self.assertIsNone(evidence(fit, None))
        model.masks.assert_called_once()
