import unittest

import numpy as np
import torch

from normal_parts.fragment_extent import alternatives, example, fit, score
from normal_parts.fragment_extent_results import MODES, compact


class FragmentTests(unittest.TestCase):
    def test_matched_corruptions(self):
        images = np.random.default_rng(42).integers(
            256, size=(4, 96, 96, 3), dtype=np.uint8
        )
        a, b = np.random.default_rng(7), np.random.default_rng(7)
        changed = False
        for _ in range(24):
            x, t = example(images, a)
            y, u = example(images, b, fragments=False)
            np.testing.assert_array_equal(x[:, :, :6], y[:, :, :6])
            np.testing.assert_array_equal(t, u)
            self.assertTrue((x[:, :, 6] > 0).any())
            changed |= not np.array_equal(x[:, :, 6], y[:, :, 6])
        self.assertTrue(changed)

    def test_roundtrip_at_border(self):
        class Echo(torch.nn.Module):
            def forward(self, x):
                return x[:, 6:7]

        image = np.zeros((100, 100, 3), np.uint8)
        m = np.zeros((100, 100), bool)
        m[:12, 68:] = True
        for rotate in (False, True):
            np.testing.assert_array_equal(score(Echo(), image, m, rotate=rotate) > 0, m)
        self.assertFalse(alternatives(Echo(), image, ~np.ones_like(m)))

    def test_mask_retention(self):
        images = np.zeros((2, 96, 96, 3), np.uint8)
        with torch.random.fork_rng(devices=[]):
            net = fit(images, 42, steps=1)
        m = np.eye(96, dtype=bool)
        for k, mask in alternatives(net, images[0], m).items():
            if not k.startswith("new"):
                self.assertTrue(mask[m].all())

    def test_reject_earlier_mask_changes(self):
        rows = {"good/000": [0, 0, 9]}
        record = {
            "probe": {},
            "images": {"good/000": [[0, 0, 9], 3, 3, {k: [0, 0, 9] for k in MODES}]},
        }
        compact(rows, record)
        record["images"]["good/000"][3]["fragment_grow0"] = [0, 0, 8]
        with self.assertRaises(ValueError):
            compact(rows, record)
        with self.assertRaises(ValueError):
            compact({"good/000": [0, 0, 8]}, record)

    def test_growth_requires_transfer(self):
        from normal_parts.fragment_extent import enable_growth

        best = {"prior": 0.7, "fragment_grow": 0.8, "jitter_grow": 0.9}
        self.assertTrue(enable_growth({"fragment": best, "jitter": best}))
        self.assertFalse(
            enable_growth({"fragment": best, "jitter": {**best, "fragment_grow": 0.69}})
        )
        for key in ("fragment", "jitter"):
            for rival in ("prior", "fragment_grow"):
                report = {"fragment": best, "jitter": best}
                report[key] = {**best, rival: 0.9}
                self.assertFalse(enable_growth(report))

    def test_inference_limits(self):
        from normal_parts.fragment_extent import FragmentContext

        class Always(torch.nn.Module):
            def forward(self, x):
                return torch.ones_like(x[:, :1])

        class Prior:
            def predict(self, image):
                return image[:, :, 0] > 0

        image = np.zeros((100, 100, 3), np.uint8)
        prior = Prior()
        active = FragmentContext(prior, Always())
        self.assertFalse(active.predict(image).any())
        image[:80, 50] = 1
        self.assertTrue(active.predict(image).all())
        np.testing.assert_array_equal(
            FragmentContext(prior, None).predict(image), prior.predict(image)
        )
        image[80, 50] = 1
        np.testing.assert_array_equal(active.predict(image), prior.predict(image))

    def test_five_product_replay(self):
        import json
        from pathlib import Path

        from normal_parts.fragment_extent_results import replay

        root = Path(__file__).resolve().parents[1]
        archive = json.loads(
            (root / "normal_parts_fragment_extent_results.json").read_text()
        )
        results = replay(root, archive)
        self.assertEqual(len(results), 5)
        for name, pairs in results.items():
            self.assertEqual(set(pairs), {"42", "7"})
            for seed, r in pairs.items():
                with self.subTest(name=name, seed=seed):
                    for key in (
                        "logical_anomalies",
                        "structural_anomalies",
                        "combined",
                    ):
                        self.assertTrue(r["selected"][key]["passed"])
                    self.assertEqual(r["selected"]["logical_anomalies"]["misses"], 0)
                    if not r["enabled"]:
                        self.assertEqual(r["selected"], r["prior"])
                    if name == "breakfast_box":
                        self.assertTrue(r["enabled"])
                        self.assertGreater(
                            r["paired_structural"]["bootstrap_interval"][0], 0
                        )
                        for baseline in (
                            r["prior"],
                            r["controls"]["dilate1"],
                            r["controls"]["fragment_grow0"],
                        ):
                            for metric in ("dice", "mean"):
                                self.assertGreater(
                                    r["selected"]["structural_anomalies"][metric],
                                    baseline["structural_anomalies"][metric],
                                )
