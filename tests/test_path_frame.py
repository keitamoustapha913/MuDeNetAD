import unittest

import numpy as np

from normal_parts.path_frame import METHODS, between, edge_position
from normal_parts.path_frame_results import substitute


class PathFrameTests(unittest.TestCase):
    def test_strongest_inward_drop_in_aligned_average(self):
        image = np.zeros((100, 64))
        image[:, 10:17] = 99
        image[:, 24:52] = 4
        self.assertEqual(edge_position([(image,), (image * 2,)]), 19.5)
        self.assertIsNone(edge_position([(np.ones_like(image),)]))

    def test_rotated_supports_clip_in_local_coordinates(self):
        left = (None, None, [1, 1], [0.8, 0.6], None)
        right = (None, None, [6, 1], [-1.0, 0.0], None)
        mask = between((3, 8), [left, right], 1.0)
        np.testing.assert_array_equal(np.where(mask[0])[0], [4])
        np.testing.assert_array_equal(np.where(mask[2])[0], [2, 3, 4])

    def setUp(self):
        self.base = {
            "item": {
                s: {"conditional": {"k": [3, [3, 5], [2, 4]]}} for s in ("42", "7")
            },
            "other": None,
        }
        self.report = {
            "item": {
                "bias": [0.0] * 17,
                "edge": 8.0,
                **{
                    s: {"k": {m: [2, 4] if m == "control" else [2, 3] for m in METHODS}}
                    for s in ("42", "7")
                },
            },
            "other": None,
        }

    def test_replace_only_final_outline(self):
        new = substitute(self.base, self.report, "both")
        self.assertEqual(new["item"]["7"]["conditional"]["k"], [3, [3, 5], [2, 3]])
        self.assertEqual(self.base["item"]["7"]["conditional"]["k"][-1], [2, 4])
        self.assertIsNone(new["other"])

    def test_changes_to_eligibility_or_control_raise(self):
        self.report["item"]["42"]["k"]["control"] = [3, 4]
        with self.assertRaisesRegex(ValueError, "Control"):
            substitute(self.base, self.report, "both")
        del self.report["item"]["42"]["k"]
        with self.assertRaisesRegex(ValueError, "decisions"):
            substitute(self.base, self.report, "both")
        self.report["item"] = None
        with self.assertRaisesRegex(ValueError, "Eligibility"):
            substitute(self.base, self.report, "edge")

    def test_nonfinite_bias_is_rejected(self):
        self.report["item"]["bias"][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "frame"):
            substitute(self.base, self.report, "both")
