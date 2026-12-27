import unittest

import numpy as np

from normal_parts.mode_islands import fields, islands
from normal_parts.mode_islands_results import apply


class TestModeIslands(unittest.TestCase):
    def test_internal_region(self):
        diff = np.zeros((140, 100), "f")
        diff[10:120, 15:85] = 100
        diff[30:70, 25:75] = 0
        diff[46:55, 46:55] = 20
        box, outer = islands(diff)
        x, y, w, h = box
        self.assertTrue(x < 50 < x + w and y < 50 < y + h)
        self.assertTrue(outer[50, 50])
        self.assertIsNone(islands(np.zeros_like(diff)))

    def test_within_between(self):
        x = np.zeros((4, 16, 16, 3), "uint8")
        x[2:] = 100
        d, n = fields(x, np.array([0, 0, 1, 1]))
        self.assertTrue((d == 50).all())
        self.assertFalse(n.any())

    def test_replay(self):
        rows = {"a": {"p": [50, 2, 2]}, "b": {}}
        data = {"a": {"images": {"p": [50, {"known": [40, 45]}]}}, "b": None}
        self.assertEqual(apply(rows, data, "known+drift")["a"]["p"], [50, 40, 45])
        self.assertEqual(apply(rows, data, "drift"), rows)
        data["a"]["images"].clear()
        with self.assertRaises(ValueError):
            apply(rows, data, "known")

    def test_combined_warning(self):
        from unittest.mock import Mock

        from normal_parts.mode_islands import IslandInspector

        prior, model = Mock(), Mock()
        inspector = IslandInspector(prior, model)
        im = object()
        model.options.return_value = {}
        self.assertIs(inspector.predict(im), prior.predict.return_value)
        model.options.return_value = {"drift": "empty"}
        self.assertEqual(inspector.predict(im), "empty")
        model.options.return_value = {"conflict": "matched"}
        self.assertEqual(inspector.predict(im), "matched")

    def test_conflict_requires_familiar_evidence(self):
        from unittest.mock import Mock

        from normal_parts.mode_islands import Islands

        model = Islands()
        model.support = np.ones((20, 20), bool)
        model.limit = [10, 20, 0.02]
        model.floor = 80
        model.measure = Mock()
        for drift, error, expected in [
            (15, 10, True),
            (21, 10, False),
            (15, 21, False),
        ]:
            model.measure.return_value = ([0, 1, drift, error, 0, 100], (0, 0))
            self.assertEqual("pair" in model.options(None), expected)
