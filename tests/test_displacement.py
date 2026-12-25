import unittest

import numpy as np
import torch

from normal_parts.displacement import Displacement, margins
from normal_parts.materials import Materials
from normal_parts.unified import evaluate


class DirectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.x = np.indices((10, 48))
        cls.group = [cls.x < 24, cls.x >= 24]
        cls.clean = [cls.field(i) for i in range(22, 27)]
        state = torch.random.get_rng_state()
        cls.model = Displacement.learn(cls.group, cls.clean, cls.clean, 42)
        torch.testing.assert_close(torch.random.get_rng_state(), state)

    @classmethod
    def field(cls, cut):
        return np.stack([cls.x < cut, cls.x >= cut], axis=-1).astype("f")

    def test_normal_and_both_replacements(self):
        for p in self.clean:
            self.assertIsNone(self.model.predict(p))
        for cut, expected in [(0, self.x < 22), (48, self.x >= 26)]:
            mask, field, event = self.model.predict(self.field(cut))
            self.assertEqual(event, "material_replacement")
            np.testing.assert_array_equal(mask, expected)
            self.assertTrue(field[mask].mean() > 0.9)

    def test_partial_shifts(self):
        for cut, bound in [(8, 22), (40, 26)]:
            mask, _, event = self.model.predict(self.field(cut))
            self.assertEqual(event, "material_shift")
            np.testing.assert_array_equal(mask, (self.x < cut) != (self.x < bound))

    def test_gate_requires_winning_over_other_direction(self):
        x = torch.tensor([[3.0, 5.0, 6.0], [6.0, 5.0, 3.0], [0.0, 3.0, 3.0]])
        np.testing.assert_array_equal(
            margins(torch.nn.Identity(), x), [[-1, 1], [-1, -3], [0, 0]]
        )

    def test_direct_path_independent_of_old_cutoff(self):
        detector = Materials()
        detector.parts = [np.ones_like(self.x, bool)]
        detector.groups = [self.group]
        detector.masks = self.group + [~detector.parts[0]]
        detector.shape = self.x.shape
        detector.statistics = lambda im: np.ones((2, 6))
        detector.classify = lambda im: np.dstack(
            [self.field(im), np.zeros_like(self.x, dtype="f")]
        )
        detector.calibrate(list(range(22, 27)))
        detector.interfaces = {0: self.model}
        detector.learn_displacement = True
        # The old mean-minus-0.18 comparison cannot fire with zero means.
        detector.mean[:] = 0
        self.assertEqual(detector.predict(8)[1], ["material_shift"])
        self.assertEqual(detector.predict(8, relations=False)[1], [])
        self.assertFalse(detector.predict(24)[1])

    def test_empty_training_or_invalid_options(self):
        self.assertIsNone(Displacement.learn(self.group, [], self.clean, 42))
        for flag in ("learn_interface", "profile_interface"):
            with self.assertRaisesRegex(ValueError, "only one"):
                evaluate(None, 42, learn_displacement=True, **{flag: True})


class DisplacementArchiveTests(unittest.TestCase):
    def test_refits_and_controls(self):
        import json
        from pathlib import Path

        from normal_parts.benchmark import summarize

        root = Path(__file__).resolve().parents[1]
        previous, current = [
            json.loads((root / f"normal_parts_{name}_results.json").read_text())
            for name in ("interface_profile", "displacement")
        ]
        options = dict(previous["options"])
        self.assertTrue(options.pop("profile_interface"))
        self.assertEqual(current["options"], dict(options, learn_displacement=True))
        self.assertEqual(summarize(current["runs"]), current["summary"])
        runs = current["runs"]["breakfast_box"]
        self.assertEqual(set(runs), {"42", "7"})
        for seed, record in runs.items():
            baseline = previous["runs"]["breakfast_box"][seed]
            self.assertEqual(record["counts"].keys(), baseline["counts"].keys())
            self.assertEqual(record["test_images"], 275)
            self.assertEqual(
                record["results"]["structural_anomalies"],
                baseline["results"]["structural_anomalies"],
            )
            changed = set()
            for key, (hits, area, truth) in record["counts"].items():
                h, a, t = baseline["counts"][key]
                self.assertEqual(truth, t)
                if (hits, area) != (h, a):
                    changed.add(key)
                    self.assertGreater(h, 0)
                    self.assertGreater(hits * (a + t), h * (area + truth))
            ids = {72, 75, 78, 79, 82}
            if seed == "7":
                ids.add(81)
            self.assertEqual(changed, {f"logical_anomalies/{i:03}" for i in ids})
            (control,) = current["controls"][seed]
            self.assertEqual(control["normal"]["neural"]["silent"], 31)
            for family, n, expected in [
                ("single", 124, 496),
                ("shift", 62, 217 if seed == "42" else 220),
            ]:
                cases = [v for k, v in control.items() if k.startswith(family + "_")]
                self.assertEqual(len(cases), 4)
                self.assertTrue(all(v["total"] == n for v in cases))
                self.assertEqual(sum(v["neural"]["correct"] for v in cases), expected)
                self.assertGreater(
                    expected, sum(v["coverage"]["correct"] for v in cases)
                )
