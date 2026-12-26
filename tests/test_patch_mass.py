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

    def test_existing_peak_has_priority_and_validation_is_strict(self):
        from normal_parts.patch_mass import SupportedPatches

        field = np.array([[0, 3, 3]], dtype="f")
        old = np.array([[True, False, False]])
        model = SimpleNamespace(
            patches=SimpleNamespace(baseline=np.zeros_like(field)),
            fields=lambda im: {"both": im},
            masks=lambda im: {"stable": old.copy()},
        )
        detector = SupportedPatches(model, [field])
        np.testing.assert_array_equal(detector.masks(field * 2)["stable"], old)
        old[:] = False
        self.assertFalse(detector.masks(field)["stable"].any())
        np.testing.assert_array_equal(detector.masks(field * 2)["stable"], field > 0)

    def test_final_rescue_preserves_existing_mask_and_other_routes(self):
        from normal_parts.patch_mass import RegionalRescue

        field = np.array([[0, 3, 3]], dtype="f")
        old = np.array([[True, False, False]])
        prior = SimpleNamespace(route="mobile", predict=lambda im: old.copy())
        model = SimpleNamespace(
            patches=SimpleNamespace(baseline=np.zeros_like(field)),
            fields=lambda im: {"both": im},
        )
        detector = RegionalRescue(prior, model, [field])
        np.testing.assert_array_equal(detector.predict(field * 2), old)
        old[:] = False
        np.testing.assert_array_equal(detector.predict(field * 2), field > 0)
        self.assertFalse(RegionalRescue(prior, None, []).predict(field * 2).any())
