import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.color_mass_gate import PeakInspector, evidence
from normal_parts.color_mass_gate_results import compare


class TestGate(unittest.TestCase):
    def test_isolated_mass(self):
        image = np.zeros((10, 20), "f")
        image[1:3, 2:4] = 2
        image[7, 10] = 3
        mass, peak = evidence([image], [2])
        self.assertAlmostEqual(mass, 1)
        self.assertAlmostEqual(peak, 1.5)

    def test_protect_prior(self):
        prior = Mock()
        colors = Mock()
        model = PeakInspector(prior, colors)
        flag = np.eye(2, dtype=bool)
        for route in ["repeated", "material", "context", "mobile"]:
            prior.route = route
            prior.detector.primary.return_value = flag
            prior.predict.return_value = flag
            self.assertIs(model.predict(None), flag)
        colors.fields.assert_not_called()

    def test_threshold(self):
        prior = Mock()
        prior.route = "repeated"
        empty = np.zeros((3, 4), bool)
        prior.detector.primary.return_value = empty
        colors = Mock()
        colors.limits = {"1.0": [2]}
        model = PeakInspector(prior, colors)
        colors.fields.return_value = [np.full((3, 4), 3, "f")]
        self.assertIs(model.predict(None), empty)
        colors.fields.return_value = [np.full((3, 4), 4, "f")]
        full = ~empty
        colors.masks.return_value = {"quarter": full}
        self.assertIs(model.predict(None), full)
        prior.predict.assert_not_called()

    def test_audit(self):
        prior = {"a": [4, 0, 0], "b": [5, 1, 2]}
        core = {
            "limits": {"1.0": [1, 2, 3]},
            "images": {k: [t, {"quarter": [1, 2]}] for k, (t, _, _) in prior.items()},
        }
        record = {
            "limits": {"color": [1, 2, 3], "mass": 2},
            "images": {
                k: [t, {"visible": [1, 2], "peak": [1, 2]}]
                for k, (t, _, _) in prior.items()
            },
        }
        self.assertEqual(compare(prior, record, core)["peak"]["a"], [4, 1, 2])
        record["images"]["a"][1]["strong"] = [2, 2]
        with self.assertRaises(ValueError):
            compare(prior, record, core)
