import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.colour_support import Support, choose, expand
from normal_parts.colour_support_results import compare


class ColourSupportTest(unittest.TestCase):
    def setUp(self):
        self.limits = {"gap": 20, "color": 2, "42": 30, "7": 20}

    def test_seed_isolation(self):
        sizes = {"7": 100, "color": 10}
        self.assertIsNone(choose(self.limits, sizes, 0, "42"))
        self.assertEqual(choose(self.limits, sizes, 0, "7"), ("7", 1))

    def test_preserve_prior(self):
        self.assertIsNone(choose(self.limits, {"gap": 500, "42": 500}, 5000, "42"))
        self.assertEqual(
            choose(self.limits, {"color": 1200, "42": 1300}, 5000, "42"), ("color", 1)
        )

    def test_gap(self):
        self.assertEqual(choose(self.limits, {"gap": 60}, 0, "42"), ("gap", 2))
        self.assertIsNone(choose(self.limits, {"gap": 30}, 0, "42"))

    def test_replay_matches_prediction(self):
        model = Support.__new__(Support)
        model.tables = {"42": None}
        model.limits = self.limits
        prior = np.zeros((32, 32), bool)
        mask = prior.copy()
        mask[10:20, 10:20] = True
        with patch.object(model, "options", return_value={"42": mask}):
            prediction = model.predict(None, prior, 42)
        self.assertEqual(prediction.sum(), 196)
        opts = {"42": [[100, int(expand(mask, i).sum())] for i in range(3)]}
        rows = {"demo": {"photo": [100, 0, 0]}}
        data = {"demo": [self.limits, {"photo": [100, opts]}]}
        self.assertEqual(
            compare(rows, data, "42", "full")["demo"]["photo"], [100, 100, 196]
        )
        data["demo"][1].clear()
        with self.assertRaises(ValueError):
            compare(rows, data, "42", "full")
