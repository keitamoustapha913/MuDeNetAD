import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.gloss_guard import GuardedGloss
from normal_parts.shift_empty import recheck


class TestShiftEmpty(unittest.TestCase):
    def setUp(self):
        self.im = np.zeros((20, 20, 3), np.uint8)
        self.m = np.zeros((20, 20), bool)
        self.m[5:10, 5:10] = True
        self.models = [Mock() for _ in range(6)]
        for model in self.models:
            model.predict.return_value = np.zeros_like(self.m)

    def test_only_shared_area_counts(self):
        self.models[-1].predict.return_value[-1, :] = True
        self.models[1].predict.return_value[:, 0] = True
        self.assertFalse(recheck(self.im, self.m, self.models).any())
        self.models[-1].predict.return_value[0, -1] = True
        self.assertIs(recheck(self.im, self.m, self.models), self.m)

    def test_empty_never_runs_model(self):
        self.assertFalse(recheck(self.im, np.zeros_like(self.m), self.models).any())
        self.models[0].predict.assert_not_called()
        with self.assertRaises(ValueError):
            recheck(self.im, self.m, self.models[:5])

    def test_guard_requires_agreement(self):
        obj = GuardedGloss()
        obj.guard = Mock()
        with patch("normal_parts.gloss.Gloss.reject", return_value=False) as base:
            self.assertFalse(obj.reject(self.im, self.m))
            obj.guard.reject.assert_not_called()
            base.return_value = True
            obj.guard.reject.return_value = False
            self.assertFalse(obj.reject(self.im, self.m))
            obj.guard.reject.return_value = True
            self.assertTrue(obj.reject(self.im, self.m))
