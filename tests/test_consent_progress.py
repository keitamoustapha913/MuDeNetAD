import unittest
from unittest.mock import patch

from normal_parts.consent_progress import compare


class ProgressTests(unittest.TestCase):
    @patch("normal_parts.consent_progress.change", return_value={})
    def test_isolate_changed_inputs(self, _):
        base = {"x": [5, 1, 2], "y": [10, 6, 9]}
        prior = base | {"x": [5, 1, 3]}
        expected = base | {"y": [10, 8, 11]}
        live = {"route": "mobile", "images": expected | {"x": [5, 3, 6]}}
        result = compare("grow", base, prior, expected, live)
        self.assertEqual(list(result["interactions"]), ["x"])
        self.assertEqual(result["changes"], ["x", "y"])
        live["images"]["y"] = [10, 7, 11]
        with self.assertRaises(ValueError):
            compare("grow", base, prior, expected, live)

    def test_cannot_invent_a_warning_or_reverse_a_trim(self):
        base = {"x": [7, 0, 0]}
        for stage, prior, new in (
            ("grow", base, [7, 1, 1]),
            ("trim", {"x": [7, 2, 3]}, [7, 3, 4]),
        ):
            with self.assertRaises(ValueError):
                compare(
                    stage, base, prior, base, {"route": "mobile", "images": {"x": new}}
                )
