import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.registered_structure import predict
from normal_parts.role_mass import Assignment, RoleMass, fit_partition, partition, shift


def slanted(seed, n):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 24, (n, 2))
    x = np.stack(
        [rng.integers(0, 8 + y[:, 0] // 2), rng.integers(8 + y[:, 1] // 2, 36)], 1
    )
    g = np.zeros((n, 24, 36), "f")
    g[np.arange(n)[:, None], y, x] = 1
    return g, (np.stack([x, y], 2) + 0.5).mean(0) * 4


class MassTests(unittest.TestCase):
    def test_slanted_partition_no_supplied_boundary(self):
        test, _ = slanted(100, 300)
        truth = np.arange(36)[None, :] < 8 + np.arange(24)[:, None] // 2
        for seed in (42, 7):
            maps, centers = slanted(seed, 500)
            nearest = partition((96, 144), centers, np.zeros(2))[2::4, 2::4] == 1
            learned = (
                partition((96, 144), *fit_partition(maps, centers))[2::4, 2::4] == 1
            )
            self.assertLess((nearest == truth).mean(), 0.95)
            self.assertLess(((test * nearest).sum((1, 2)) == 1).mean(), 0.9)
            np.testing.assert_array_equal(learned, truth)
            np.testing.assert_array_equal(
                (test * learned).sum((1, 2)), np.ones(len(test))
            )

    def test_requires_separation_from_double(self):
        zones = np.array([[1, 1, 2, 2]], np.uint8)
        offset = np.array([0, 0])
        self.assertIsNone(Assignment.fit(zones, [(offset, np.zeros_like(zones))], 2))
        a = Assignment.fit(zones, [(offset, np.ones_like(zones))], 2)
        self.assertEqual(a.threshold(0.7), 1.5)
        self.assertEqual(a.threshold(1.5), 1.75)
        self.assertIsNone(a.threshold(2))
        self.assertIsNone(a.threshold(3))
        self.assertIsNone(Assignment(zones, a.typical, 0.6, 1.3).threshold(0.9))

    def test_visible_extra_foreground_only(self):
        zones = np.uint8([[1, 1, 2, 2, 2]])
        a = Assignment(zones, np.array([1, 1]), 1, 1)
        model = RoleMass(None, None, {"learned": a, "inactive": None})
        model.features = Mock(
            return_value=(np.array([0, 0]), np.array([[0.5, 1, 1, 0, 1]]))
        )
        masks = model.masks(None, {"learned": {"limit": 1.5}, "inactive": None})
        self.assertEqual(list(masks), ["learned"])
        mask, roles = masks["learned"]
        np.testing.assert_array_equal(mask, [[False, False, True, False, True]])
        self.assertEqual(roles, [1])

    @patch("normal_parts.registered_structure.register", side_effect=lambda x, y: y)
    def test_hidden_pixels_are_filled_before_structure_check(self, register):
        reference = np.full((16, 16), 100, np.uint8)
        model = Mock(ref=reference, limit=1)
        frame = Mock()
        offset = np.array([2, -3])
        frame.estimate.return_value = offset
        mask = np.zeros(reference.shape, bool)
        mask[6, 6] = True
        mask[0, 0] = True
        model.response.return_value = (2, mask)
        image = np.repeat(shift(reference, offset)[:, :, None], 3, axis=2)
        result = predict(model, frame, image)
        np.testing.assert_array_equal(register.call_args.args[0], reference)
        self.assertEqual(result.sum(), 1)
        self.assertTrue(result[3, 8])
        model.response.return_value = (1, mask)
        self.assertIsNone(predict(model, frame, image))


class FootprintTests(unittest.TestCase):
    def test_support_follows_registered_motion(self):
        from normal_parts.role_mass import repeat_support

        a = np.array([[0, 1, 1, 0]], "f")
        b = np.array([[1, 1, 0, 0]], "f")
        seen = repeat_support(
            [(np.array([0, 0]), a), (np.array([1, 0]), shift(b, [1, 0]))]
        )
        np.testing.assert_array_equal(seen[0], a > 0)
        np.testing.assert_array_equal(seen[1], b > 0)
        labels = np.uint8([[1, 1, 1, 2]])
        model = RoleMass(
            Mock(), None, {"learned": Assignment(labels, None, 0, 0)}, seen
        )
        model.frame.estimate.return_value = np.array([0, 0])
        extra = np.array([[False, False, False, True]])
        masks = model.footprints(None, [0], extra)
        np.testing.assert_array_equal(masks["once"], [[1, 1, 1, 1]])
        np.testing.assert_array_equal(masks["repeat"], [[0, 1, 0, 1]])

    def test_paired_results(self):
        import json
        from pathlib import Path

        from normal_parts.mass_results import with_structure

        root = Path(__file__).resolve().parents[1]

        def load(label):
            return json.loads((root / f"normal_parts_{label}_results.json").read_text())

        runs = load("role_mass")
        structure = load("structure_scan")
        prior = load("role_scan")
        summary = with_structure(runs, structure)
        self.assertEqual(set(runs), set(prior))
        self.assertEqual(set(runs), set(structure))
        recovered = []
        for product, seeds in runs.items():
            for seed, record in seeds.items():
                self.assertEqual(record["usable"], prior[product][seed]["usable"])
                self.assertEqual(
                    structure[product][seed]["usable"], product == "pushpins"
                )
                if not record["usable"]:
                    continue
                for k in ("original", "shifted"):
                    results = summary[product][seed][k]
                    self.assertFalse(results["nearest"]["active"])
                    self.assertEqual(
                        results["learned"]["active"], product == "pushpins"
                    )
                    original = prior[product][seed][k]["images"]
                    current = record[k]["images"]
                    self.assertEqual(original.keys(), current.keys())
                    for key, v in current.items():
                        for label in (
                            "spatial",
                            "foreground",
                            "zero",
                            "neutral",
                            "pooled",
                        ):
                            self.assertEqual(original[key].get(label), v.get(label))
                        if "learned_union" in v:
                            for label in ("learned_union", "whole", "once", "repeat"):
                                h, p, roles = v[label]
                                self.assertTrue(0 <= h <= min(p, v["foreground"]))
                                self.assertEqual(roles, v["learned_union"][2])
                            self.assertLessEqual(v["repeat"][1], v["once"][1])
                            self.assertLessEqual(v["once"][1], v["whole"][1])
                    if product == "pushpins":
                        self.assertGreater(
                            results["learned"]["dice"], results["nearest"]["dice"]
                        )
                        self.assertGreater(
                            results["learned"]["mean"], results["nearest"]["mean"]
                        )
                        if k == "original":
                            recovered.append(
                                {
                                    key
                                    for key, v in current.items()
                                    if key.startswith("logical_anomalies/")
                                    and v.get("learned_union", [0])[0]
                                    and not v.get("spatial", [0])[0]
                                }
                            )
                            self.assertEqual(results["learned_aligned"]["overlap"], 91)
                            self.assertEqual(
                                results["learned_aligned"]["clean_alarms"], 0
                            )
                        else:
                            self.assertLess(
                                results["learned_aligned"]["clean_alarms"],
                                results["learned_raw"]["clean_alarms"],
                            )
        self.assertEqual(len(recovered), 2)
        self.assertEqual(recovered[0], recovered[1])
        self.assertEqual(len(recovered[0]), 31)
