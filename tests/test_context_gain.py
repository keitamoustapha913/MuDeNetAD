import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.context_gain import ContextGain
from normal_parts.context_gain_results import overlap


class ContextGainTests(unittest.TestCase):
    def setUp(self):
        self.inspector = ContextGain.__new__(ContextGain)
        self.old = np.eye(4, dtype=bool)
        self.inspector.prior = Mock(spec=["predict"])
        self.inspector.prior.predict.return_value = self.old
        self.inspector.local = None
        self.inspector.limits = np.ones(4)
        self.inspector.pairs = [Mock(), Mock()]
        self.mask = np.ones_like(self.old)
        for pair in self.inspector.pairs:
            pair.limits = (3, 0.2)
            pair.propose.return_value = (4, 0.8, self.mask)

    @patch("normal_parts.context_gain.local_scores", return_value=[1, 1, 1, 1])
    def test_quality_and_mass(self, _):
        self.assertIs(self.inspector.predict(None), self.mask)
        for option in [(4, 0.5, self.mask), (3, 0.8, self.mask), (4, 0.9, self.old)]:
            self.inspector.pairs[-1].propose.return_value = option
            self.assertIs(self.inspector.predict(None), self.old)

    @patch("normal_parts.context_gain.local_scores", return_value=[1, 1, 2, 1])
    def test_position_warning(self, _):
        self.assertIs(self.inspector.predict(None), self.old)
        self.inspector.pairs[0].propose.assert_not_called()

    @patch("normal_parts.context_gain.local_scores", return_value=[0] * 4)
    def test_disagree(self, _):
        self.old[1:] = False
        self.mask[:2] = False
        self.inspector.pairs[1].propose.return_value = (4, 0.8, ~self.mask)
        self.assertIs(self.inspector.predict(None), self.old)

    def test_indeterminate_counts(self):
        with self.assertRaises(ValueError):
            overlap([2, 4], [2, 4], 5)
        self.assertTrue(overlap([3, 5], [4, 5], 5))

    def test_quality_scaled_area(self):
        from normal_parts.context_gain import accept

        self.assertFalse(accept(100, 210, 0.55, 0.3))
        self.assertTrue(accept(100, 150, 0.9, 0.3))
        self.assertFalse(accept(100, 150, 0.9, 0.95))
        self.assertFalse(accept(0, 200, 0.9, 0.1))
        self.assertFalse(accept(100, 300, 0.5, 0.1))
