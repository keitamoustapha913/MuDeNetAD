import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.context_calibration import Calibrated, CalibratedPair
from normal_parts.context_calibration_results import audit


class TestCalibration(unittest.TestCase):
    def test_suppressed_outlier(self):
        with (
            patch("normal_parts.context_calibration.ContextCheck") as model,
            patch.object(
                Calibrated,
                "propose",
                side_effect=[(30, -1, None), (3, 1, None), (10, 2, None)],
            ),
        ):
            model.return_value.limits = {"average": 30}
            check = Calibrated(None, range(3), (42, 7))
            self.assertEqual(check.limits, [30, 10, 2])

    def test_pair_confirmation(self):
        pair = CalibratedPair.__new__(CalibratedPair)
        mask = np.eye(2, dtype=bool)
        a, b = Mock(), Mock()
        pair.models = [a, b]
        for m in pair.models:
            m.original = 15
            m.limit = 5
            m.propose.return_value = (10, 1, mask)
        result = pair.evaluate(None)[0]
        self.assertNotIn("original_primary", result)
        self.assertIs(result["limit_primary"], mask)
        b.propose.return_value = (5, 1, mask)
        self.assertEqual(pair.evaluate(None)[0], {})
        b.propose.return_value = (8, -1, mask)
        self.assertEqual(pair.evaluate(None)[0], {})

    def test_corrupted_archive(self):
        old = {"limits": [{"average": 15}] * 2, "images": {"a": [10, {}]}}
        rec = {
            "limits": [[15, 5, 1]] * 2,
            "scores": {"a": [[10, 1], [9, 2]]},
            "images": {
                "a": [
                    10,
                    {
                        "limit_" + n: [3, 4]
                        for n in ("primary", "secondary", "union", "intersection")
                    },
                ]
            },
        }
        audit(rec, old)
        rec["scores"]["a"][0][0] = 4.0
        with self.assertRaises(ValueError):
            audit(rec, old)

    def test_empty_reference_fallback(self):
        from normal_parts.context_calibration import reliable

        scores = [(9, 1), (8, 1)]
        self.assertTrue(reliable(scores, [[15, 5, 1], [12, 7, 2]]))
        self.assertFalse(reliable(scores, [[15, 5, 1], [12, 0, 0]]))
        self.assertFalse(reliable([(9, 0.2), (8, 1)], [[15, 5, 1], [12, 7, 2]]))

    def test_existing_warning(self):
        from normal_parts.context_calibration import CalibratedInspector

        prior, model = Mock(), Mock()
        mask = np.eye(2, dtype=bool)
        prior.predict.return_value = mask
        self.assertIs(CalibratedInspector(prior, model).predict(None), mask)
        model.evaluate.assert_not_called()

    def test_decision_matches_control(self):
        from normal_parts.context_calibration import CalibratedInspector

        prior, model = Mock(), Mock()
        mask = np.eye(2, dtype=bool)
        prior.predict.return_value = np.zeros_like(mask)
        model.limits = [[15, 5, 1], [12, 7, 2]]
        inspector = CalibratedInspector(prior, model)
        model.evaluate.return_value = ({"limit_primary": mask}, [(9, 1), (8, 1)])
        self.assertIs(inspector.predict(None), mask)
        model.evaluate.return_value = ({"limit_primary": mask}, [(9, 1), (8, 0.1)])
        self.assertFalse(inspector.predict(None).any())
