import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.color_majority import MajorityInspector
from normal_parts.color_majority_results import alternatives


class TestMajority(unittest.TestCase):
    def setUp(self):
        self.prior = Mock(route="context")
        self.primary = np.eye(4, dtype=bool)
        self.prior.predict.return_value = self.primary
        self.colors = Mock()
        self.colors.limits = {"1.0": [1]}
        self.colors.fields.return_value = [np.full((4, 4), 2.1, "f")]
        self.color = np.fliplr(self.primary)
        self.full = self.color.copy()
        self.colors.masks.return_value = {"quarter": self.color, "full": self.full}
        self.model = MajorityInspector(self.prior, self.colors)

    def test_strict_majority(self):
        self.full[:1] = False
        self.assertIs(self.model.predict(None), self.color)
        self.full[:2] = False
        self.assertIs(self.model.predict(None), self.primary)

    def test_fallback_is_unchanged(self):
        self.colors.fields.return_value = [np.full((4, 4), 2, "f")]
        self.assertIs(self.model.predict(None), self.primary)
        self.primary[:] = False
        self.full[:] = False
        self.assertIs(self.model.predict(None), self.color)
        self.colors.fields.return_value = [np.full((4, 4), 1.5, "f")]
        self.assertIs(self.model.predict(None), self.primary)

    def test_no_palette(self):
        self.model.colors = None
        self.assertIs(self.model.predict(None), self.primary)

    def test_replay_does_not_choose_using_overlap(self):
        prior = {"x": [5, 5, 5]}
        gate = {
            "limits": {"color": [1], "mass": 1},
            "images": {
                "x": [5, {key: [0, 4] for key in ("visible", "peak", "strong")}]
            },
        }
        core = {
            "limits": {"1.0": [1]},
            "images": {"x": [5, {"quarter": [0, 4], "full": [0, 3]}]},
        }
        self.assertEqual(alternatives(prior, gate, core)["majority"]["x"], [5, 0, 4])
        core["images"]["x"][1]["full"] = [0, 5]
        with self.assertRaises(ValueError):
            alternatives(prior, gate, core)
