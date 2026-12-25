import copy
import unittest

import numpy as np
import torch

from normal_parts.dense_paste import DensePaste
from normal_parts.spatial_response import (
    NormalResponse,
    SpatialResponse,
    extract,
    region,
)
from normal_parts.spatial_response_results import MODES, audit


class SpatialTest(unittest.TestCase):
    def test_registered_expected_feature(self):
        rng = np.random.default_rng(42)
        reference = rng.normal(size=(11, 12, 3))
        normal = NormalResponse.fit(
            reference[None] + rng.normal(0, 0.01, (16, 11, 12, 3))
        )
        correct = normal.score(reference)
        self.assertLess(correct.mean(), normal.score(reference, shift=True).mean())
        shifted = NormalResponse(
            np.roll(normal.mean, 5, 0), np.roll(normal.scale, 5, 0)
        )
        np.testing.assert_allclose(
            normal.score(reference, shift=True), shifted.score(reference)
        )

    def test_constant_region_and_incompatible_size(self):
        normal = NormalResponse.fit(np.zeros((8, 13, 16)))
        self.assertTrue(np.isfinite(normal.score(np.ones((13, 16)))).all())
        with self.assertRaises(ValueError):
            normal.score(np.ones((12, 16)))

    def test_local_deviation(self):
        score = np.zeros((40, 60), "f")
        score[12:22, 8:15] = 7
        score[15:19, 40:44] = 3
        peak, mask = region(score, (160, 240))
        self.assertAlmostEqual(peak, 7, places=4)
        self.assertTrue(mask[64, 48])
        self.assertFalse(mask[64, 168])

    def test_original_output_unchanged(self):
        rng = np.random.default_rng(7)
        im = rng.integers(0, 256, (180, 196, 3), dtype="uint8")
        net = DensePaste().to(memory_format=torch.channels_last).eval()
        field, hidden, raw = extract(net, im)
        np.testing.assert_array_equal(field, net.field(im))
        self.assertEqual(hidden.shape, (45, 49, 12))
        self.assertEqual(raw.shape, (45, 49, 6))

    def test_normal_maximum(self):
        rng = np.random.default_rng(7)
        images = rng.integers(0, 256, (6, 128, 160, 3), dtype="uint8")
        model = DensePaste().eval()
        detector = SpatialResponse.learn(model, images[:4], images[4:])
        self.assertFalse(detector.predict(images[4]).any())
        self.assertFalse(detector.predict(images[5]).any())

    def test_verify_control(self):
        old = {"limit": 2, "stress": {"one": [10, 3, 5, 1]}, "images": {}}
        r = {
            "limits": dict.fromkeys(MODES, 2),
            "images": {},
            "stress": {"one": [10, {k: [3, 5, 1] for k in MODES}]},
        }
        r["validation"] = [dict.fromkeys(MODES, 2) for _ in range(4)]
        audit(r, old)
        for key in ("original", "hidden"):
            bad = copy.deepcopy(r)
            bad["stress"]["one"][1][key][0] = 4 if key == "original" else 6
            with self.assertRaises(ValueError):
                audit(bad, old)

    def test_tied_peaks(self):
        from normal_parts.spatial_response_results import auc

        self.assertEqual(auc([0, 1], [1, 2]), 87.5)

    def test_joint_peak_is_calibrated_on_intact_pairs(self):
        from normal_parts.spatial_response import JointPeak

        rows = [{"original": 1, "hidden": 8}, {"original": 3, "hidden": 4}]
        model = JointPeak.fit(rows)
        self.assertEqual(model.limit, 0.0)
        self.assertGreater(model.score(3, 8), model.limit)
        constant = JointPeak.fit(rows[:1] * 2)
        self.assertEqual(constant.score(1, 8), 0.0)

    def test_archived_five_product_comparison(self):
        from pathlib import Path

        from normal_parts.spatial_response_results import run

        results = run(Path("."))
        self.assertEqual(set(results), {"42", "7"})
        for methods in results.values():
            hidden = methods["hidden"]["summary"]
            self.assertEqual(hidden["calibrated"]["good"]["images"], 575)
            self.assertEqual(
                hidden["calibrated"]["structural_anomalies"]["images"], 432
            )
            for control in ("original", "shifted", "random"):
                self.assertGreater(
                    hidden["proposals"]["structural_anomalies"]["mean"],
                    methods[control]["summary"]["proposals"]["structural_anomalies"][
                        "mean"
                    ],
                )
            for p in methods["joint"]["products"].values():
                self.assertFalse(any(h for _, h, _ in p["changes"].values()))
