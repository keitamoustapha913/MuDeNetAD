import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.imprint import Imprint
from normal_parts.spin import SpinInspector, match, prefer_turn, rotated
from normal_parts.spin_results import inspect


class TestSpin(unittest.TestCase):
    def test_quarter_turn_and_recovery(self):
        ref = np.random.default_rng(42).normal(size=(14, 23)).astype("f")
        turned, _ = rotated(ref, 90)
        np.testing.assert_allclose(turned, np.rot90(ref), atol=1e-6)
        feature = np.zeros((80, 80), "f")
        feature[20:43, 38:52] = turned
        part = Imprint(np.array([31, 25]), ref, 12, motion=np.array([9, 9]))
        score, matrix = match(feature, part, 90)
        self.assertGreater(score, 0.99)
        np.testing.assert_allclose(matrix @ [11, 6.5, 1], [44.5, 31], atol=0.01)

    def test_preserve_broad_alarm(self):
        self.assertTrue(prefer_turn(100, 75))
        self.assertFalse(prefer_turn(220, 100))
        prior = Mock()
        self.assertIs(
            SpinInspector(prior, None).predict(None), prior.predict.return_value
        )

    def test_tightening_requires_exact_mask_and_no_component_alarm(self):
        wide = np.ones((5, 5), bool)
        wide[0] = False
        small = wide.copy()
        small[1] = False
        model = SpinInspector(Mock(), Mock())
        model.spin.masks.return_value = {}
        model.prior.predict.return_value = wide
        detector = model.prior.prior.detector
        surface = detector.prior.prior.residual
        surface.masks.return_value = {"wide": wide, "tight": small}
        detector.composition.predict.return_value = wide
        self.assertIs(model.predict(None), wide)
        detector.composition.predict.return_value = ~np.ones_like(wide)
        self.assertIs(model.predict(None), small)
        surface.masks.return_value = {"wide": wide[::-1], "tight": small}
        self.assertIs(model.predict(None), wide)

    def test_reject_inconsistent_relaxed_prediction(self):
        record = {
            "limits": {"minimum": [0.5], "gain": [0.1]},
            "images": {"a": [10, {"normal_turn": [8, 12], "relative_turn": [5, 15]}]},
        }
        with self.assertRaises(ValueError):
            inspect(record, {"a": [10, 5, 8]})
