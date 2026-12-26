import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.patch_mass import project, regions
from normal_parts.patch_mass_results import replay


class RegionalEvidence(unittest.TestCase):
    def test_isolated_peak_and_distributed_support(self):
        field = np.array([[8, 0, 4, 4, 4]], dtype="f")
        model = SimpleNamespace(
            patches=SimpleNamespace(baseline=np.ones_like(field)),
            fields=lambda _: {"both": field},
        )
        labels, values = regions(model, None)
        self.assertEqual(values["peak"].tolist(), [0, 7, 3])
        self.assertEqual(values["mass"].tolist(), [0, 7, 9])
        self.assertEqual(
            project(labels, values["mass"], 7, (1, 5)).tolist(),
            [[False, False, True, True, True]],
        )

    def test_replay_preserves_nonempty_warning(self):
        values = {"peak": 3, "mass": 3, "joint": 3}
        limits = dict.fromkeys(values, 2)
        row = [values, {key: [9, 4, 5] for key in [*values, "stable"]}]
        old = {"a": [9, 1, 1], "b": [9, 0, 0]}
        data = {
            "limits": {**limits, "stable": 2},
            "validation": [limits],
            "images": dict.fromkeys(old, row),
        }
        self.assertEqual(replay(old, data)["mass"], {"a": [9, 1, 1], "b": [9, 4, 5]})
        data["limits"]["joint"] = 1
        with self.assertRaises(ValueError):
            replay(old, data)
