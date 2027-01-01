import unittest

import numpy as np

from curved_consensus import Consensus, combine
from curved_consensus_audit import apply


class CurvedTests(unittest.TestCase):
    def test_require_overlap(self):
        a = np.array([[True, False]])
        self.assertFalse(combine(a, ~a)["agreement"].any())
        self.assertTrue(combine(a, np.ones_like(a))["agreement"].all())
        with self.assertRaises(ValueError):
            combine(a, a.astype(float))

    def test_existing_prediction_is_untouched(self):
        a = np.array([[True, False]])
        self.assertIs(Consensus.__new__(Consensus).predict(None, a), a)

    def test_union_accounting_and_preservation(self):
        choices = {
            "42": [6, 2, 3],
            "7": [6, 3, 4],
            "intersection": [6, 1, 2],
            "agreement": [6, 4, 5],
        }
        base = {"p": {"x": [6, 0, 0], "y": [6, 1, 1]}}
        empty = {"p": {"x", "y"}}
        rows = [["p", [True, True], 2, {"x": choices, "y": choices}]]
        revised = apply(base, rows, "agreement", empty)
        self.assertEqual(revised["p"], {"x": [6, 4, 5], "y": [6, 1, 1]})
        choices["agreement"][1] = 5
        with self.assertRaises(ValueError):
            apply(base, rows, "agreement", empty)

    def test_surface_review_only_runs_on_empty_joint_predictions(self):
        from unittest.mock import Mock

        from surface_inspector import SurfaceInspector

        blank = np.zeros((4, 4), bool)
        mask = np.eye(4, dtype=bool)
        image = np.zeros((4, 4, 3), np.uint8)
        joint, conflict, surface = Mock(), Mock(), Mock()
        joint.predict.side_effect = [blank, mask]
        model = SurfaceInspector(joint, conflict, surface)
        self.assertIs(model.predict(image), surface.predict.return_value)
        self.assertIs(model.predict(image), conflict.predict.return_value)
        surface.predict.assert_called_once_with(image, blank)
        conflict.predict.assert_called_once_with(image, mask)
