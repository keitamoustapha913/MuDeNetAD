import unittest

import cv2 as cv
import numpy as np
import torch

from localization_metrics import BIN
from normal_parts.interface_profile import InterfaceProfile, examples, resize_ranked
from normal_parts.interface_profile_check import paired
from normal_parts.unified import evaluate


class ProfileTests(unittest.TestCase):
    def setUp(self):
        _, self.x = np.indices((8, 48))
        self.group = [self.x < 24, self.x >= 24]
        self.clean = [self.field(i) for i in range(22, 27)]

    def field(self, cut):
        return np.stack([self.x < cut, self.x >= cut], axis=-1).astype("f")

    def test_artificial_profiles_have_the_requested_types(self):
        rows = torch.from_numpy(self.field(24)[0].T[None])
        batch, y = examples(rows, 24, 128)
        self.assertEqual(y.sum(), 64)
        transitions = batch[:, 0].diff().abs().sum(1)
        torch.testing.assert_close(y, transitions)

    def test_learned_selection_and_mask(self):
        state = torch.random.get_rng_state()
        model = InterfaceProfile.learn(self.group, self.clean, self.clean, 42)
        torch.testing.assert_close(torch.random.get_rng_state(), state)
        for cut in (0, 22, 23, 24, 25, 26, 48):
            self.assertIsNone(model.predict(self.field(cut)))
        for cut, bound in [(9, 22), (39, 26)]:
            mask, evidence = model.predict(self.field(cut))
            self.assertTrue(evidence[mask].mean() > 0.5)
            np.testing.assert_array_equal(mask, (self.x < cut) != (self.x < bound))

    def test_swapping_sources_and_rotating(self):
        def learn(turn):
            group = [np.rot90(mask, turn) for mask in self.group]
            normal = [np.rot90(field, turn) for field in self.clean]
            return InterfaceProfile.learn(group, normal, normal, 7, steps=100)

        one, two = learn(0), learn(1)
        self.assertEqual(one.report(), two.report())
        for a, b in zip(
            one.predict(self.field(13)),
            two.predict(np.rot90(self.field(13))),
            strict=True,
        ):
            np.testing.assert_array_equal(np.rot90(a), b)

    def test_interpolation_preserves_decisions(self):
        support = self.x < 40
        score = np.float32((self.x > 11) & (self.x < 19)) * 0.95
        score[:, 44:] = 0.8
        rng = np.random.default_rng(42)
        for shape in ((30, 193), (37, 205), (8, 48)):
            original = cv.resize(score, shape[::-1])
            evidence = rng.random(self.x.shape).astype("f") * support
            ranked = resize_ranked(score, shape, [(support, evidence)])
            self.assertFalse(np.array_equal(original, ranked))
            np.testing.assert_array_equal(
                np.rint(original * 255) >= BIN, np.rint(ranked * 255) >= BIN
            )
            np.testing.assert_array_equal(ranked[:, -1], original[:, -1])

    def test_independent_composites(self):
        left = self.field(24)[0]
        right = left * 0.8
        for single in (0, 1, None):
            row = paired(left, right, 24, 0.25, single)
            np.testing.assert_allclose(row[:12].sum(1), 1)
            np.testing.assert_allclose(row[12:].sum(1), 0.8)
            self.assertEqual(len(np.unique(row.argmax(1))), 2 if single is None else 1)

    def test_mutually_exclusive(self):
        with self.assertRaisesRegex(ValueError, "only one"):
            evaluate(None, 42, profile_interface=True, learn_interface=True)


class ProfileArchiveTest(unittest.TestCase):
    def test_refits_and_controls(self):
        import json
        from pathlib import Path

        from normal_parts.benchmark import summarize

        root = Path(__file__).resolve().parents[1]
        previous, current = [
            json.loads((root / f"normal_parts_{name}_results.json").read_text())
            for name in ("material_interface", "interface_profile")
        ]
        options = dict(previous["options"])
        self.assertTrue(options.pop("learn_interface"))
        self.assertEqual(current["options"], dict(options, profile_interface=True))
        self.assertEqual(summarize(current["runs"]), current["summary"])
        runs = current["runs"]["breakfast_box"]
        self.assertEqual(set(runs), {"42", "7"})
        for seed, record in runs.items():
            baseline = previous["runs"]["breakfast_box"][seed]
            self.assertEqual(record["counts"], baseline["counts"])
            self.assertEqual(record["test_images"], 275)
            self.assertEqual(len(record["interface_profiles"]), 1)
            self.assertEqual(
                record["results"]["structural_anomalies"],
                baseline["results"]["structural_anomalies"],
            )
            for metric in ("pixel_auroc", "image_auroc", "aupro_30"):
                self.assertGreater(
                    record["results"]["logical_anomalies"][metric],
                    baseline["results"]["logical_anomalies"][metric],
                )
            cases = current["controls"][seed][0]["cases"]
            for key, n in [("single", 496), ("unchanged", 31)]:
                self.assertEqual(cases[key], {"images": n, "neural": 0, "width": 0})
            for key, case in cases.items():
                if key.startswith("shift_"):
                    self.assertEqual(case["images"], 62)
                    self.assertGreater(case["neural"], case["width"])
                    self.assertLessEqual(case["neural"], 62)
