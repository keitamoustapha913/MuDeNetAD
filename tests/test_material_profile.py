import unittest

import numpy as np

from normal_parts.material_profile import (
    attributes,
    choose,
    interval,
    learn_blends,
    limits_from,
)
from normal_parts.material_profile_results import compare


class MaterialProfileTests(unittest.TestCase):
    def setUp(self):
        self.stats = {
            k: [i, 20]
            for k, i in zip(
                ("soft", "firm", "hard", "stat"), (120, 115, 110, 100), strict=True
            )
        }
        self.sizes = {"soft": 150, "hard": 92, "hardmap": 110}
        self.limits = dict.fromkeys(self.stats, 50)
        self.cal = [[1, {k: [v, 0] for k, v in self.limits.items()}]]

    def decision(self, prior, sim=1, patch=None):
        return choose(sim, self.stats, self.sizes, self.limits, prior, 500, patch or {})

    def test_require_agreement_before_expansion(self):
        self.assertEqual(self.decision(68), "soft")
        self.stats["hard"][0] = 60
        self.assertIsNone(self.decision(68))

    def test_contradictory_material_protects_large_alert(self):
        self.assertEqual(self.decision(510), "hard")
        self.stats["stat"][0] = 400
        self.assertIsNone(self.decision(510))

    def test_clear_only_when_all_checks_normal(self):
        self.assertEqual(self.decision(0), "hardmap")
        self.stats = self.cal[0][1]
        self.assertEqual(self.decision(510), "clear")
        self.assertIsNone(self.decision(500))
        self.assertIsNone(self.decision(510, 0.99))
        self.assertIsNone(self.decision(510, 1, {"rotated": 900}))
        self.assertEqual(self.decision(510, 0.8, {"1.5_2": 80}), "patch")

    def test_interval_skips_occlusion(self):
        ok = np.ones((12, 8), bool)
        ok[3:7] = False
        score = np.zeros_like(ok, float)
        score[:9] = 1
        self.assertEqual(interval(ok, ok, score, 0.5), 9)
        self.assertEqual(interval(ok, ~np.ones_like(ok), score, 0.5), 0)
        self.assertEqual(interval(ok, ok, score, 1), 0)

    def test_calibration(self):
        self.assertEqual(limits_from(self.cal), self.limits)
        with self.assertRaises(ValueError):
            limits_from([])

    def test_replay_does_not_use_overlap(self):
        rows = {"a": {"i": [10, 5, 68]}}
        tracks = {"a": {"images": {"i": [10, [], {}]}}}
        opts = {k: [0, v] for k, v in self.sizes.items()}
        data = {
            "a": {
                "cal": self.cal,
                "area": 500,
                "images": {"i": [10, 1, self.stats, opts]},
            }
        }
        self.assertEqual(compare(rows, data, tracks)["a"]["i"], [10, 0, 150])
        self.assertEqual(rows["a"]["i"], [10, 5, 68])
        tracks["a"]["images"]["i"][0] = 8
        with self.assertRaises(ValueError):
            compare(rows, data, tracks)

    def test_network_separates_artificial_mixtures(self):
        import torch

        x = np.ones((40, 3), "f") * 50
        good = attributes(x, x, x * 0)
        bad = attributes(x * 2, x, x * 0)
        net = learn_blends(good, bad, 7)
        with torch.no_grad():
            self.assertLess(float(net(torch.from_numpy(good)).mean()), 0)
            self.assertGreater(float(net(torch.from_numpy(bad)).mean()), 0)
