import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.slot_repair import ExtendedInspector, accept, extension_options
from normal_parts.slot_repair_results import compare


class ExtensionTests(unittest.TestCase):
    def test_require_shape_and_continuity(self):
        self.assertFalse(accept(0.7, 60, 0.88, 30))
        self.assertFalse(accept(0.9, 10, 0.88, 30))
        self.assertTrue(accept(0.9, 30, 0.88, 30))

    def test_empty_insertion(self):
        self.assertEqual(
            extension_options(None, None, None, np.zeros((4, 4), bool)), (0, 0, {})
        )

    @patch("normal_parts.slot_repair.traces", return_value=(60, 4, None))
    def test_follow_offset_in_rotated_frame(self, trace):
        atlas = SimpleNamespace(size=[5, 14], start=6, end=20, r=16)
        surface = SimpleNamespace(model=SimpleNamespace(atlas=atlas, weak=30))
        template = np.zeros((9, 9), "f")
        template[1:8, 3:6] = 1
        mask = np.zeros((50, 50), bool)
        mask[17:24, 19:22] = True
        inspector = ExtendedInspector.__new__(ExtendedInspector)
        inspector.surface = surface
        inspector.bank = [(template, np.array([0.0, 1.0]))]
        inspector.floor = 0.9
        im = np.zeros((50, 50, 3), "B")
        opts = {"softdiff": mask, "softdiffwide": mask.copy()}
        output = inspector.insertion(im, opts)
        self.assertTrue(output[40, 16])
        self.assertFalse(output[40, 20])
        self.assertTrue(output[mask].all())
        trace.return_value = (0, 4, None)
        np.testing.assert_array_equal(inspector.insertion(im, opts), mask)

    def test_replay_preserves_prior_veto_and_ignores_overlap(self):
        rows = {"a": {"b": [9, 7, 10]}}
        data = {
            "a": {
                "weak": 30,
                "floor": 0.9,
                "images": {"b": [9, 0.92, 40, 10, {"visible": [0, 15]}]},
            }
        }
        self.assertEqual(compare(rows, rows, data)["a"]["b"], [9, 0, 15])
        self.assertEqual(compare(rows, {"a": {"b": [9, 2, 20]}}, data), rows)
        data["a"]["images"]["b"][3] = 11
        with self.assertRaises(ValueError):
            compare(rows, rows, data)
