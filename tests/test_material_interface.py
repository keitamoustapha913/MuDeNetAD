import unittest

import numpy as np

from normal_parts.material_interface import MaterialInterface, distance


class MaterialInterfaceTest(unittest.TestCase):
    def test_refine_relative_to_normal_range(self):
        y, x = np.indices((30, 40))
        support = (x > 3) & (x < 37) & (y > 1) & (y < 28)
        for turn in range(4):
            for reverse in [False, True]:

                def pair(at, turn=turn, reverse=reverse):
                    masks = [np.rot90(support & m, turn) for m in (x < at, x >= at)]
                    return masks[::-1] if reverse else masks

                def field(at):
                    return np.stack(pair(at), axis=-1).astype("f")

                model = MaterialInterface.learn(
                    pair(20), [field(i) for i in range(18, 23)]
                )
                self.assertIsNotNone(model)
                for at in range(18, 23):
                    self.assertIsNone(model.predict(field(at)))
                for at, bound in [(10, 18), (30, 22)]:
                    expected = np.rot90(support & ((x < at) != (x < bound)), turn)
                    np.testing.assert_array_equal(model.predict(field(at)), expected)
                for at in (4, 6, 34, 37):
                    self.assertIsNone(model.predict(field(at)))
                self.assertIsNone(model.predict(field(20) * 0))
                self.assertIsNone(model.predict(np.full_like(field(20), 0.5)))

    def test_curved_interface(self):
        y, x = np.indices((45, 45))
        inside = (x - 22) ** 2 + (y - 22) ** 2 <= 100
        group = [inside, ~inside]
        p = np.stack(group, axis=-1).astype("f")
        model = MaterialInterface.learn(group, [p])
        expanded = np.rint(distance(inside)) <= 5
        band = model.predict(np.stack([expanded, ~expanded], axis=-1).astype("f"))
        expected = expanded & ~inside
        self.assertGreater((band & expected).sum() / (band | expected).sum(), 0.9)

    def test_declines_unreliable_partitions(self):
        a = np.eye(5, dtype=bool)
        p = np.stack([a, ~a], axis=-1).astype("f")
        for group, validation in [
            ([a, ~a], []),
            ([a, a], [p]),
            ([a, a & ~a], [p]),
            ([a, ~a], [p * 0]),
            ([a, ~a], [p[:, :, ::-1]]),
        ]:
            self.assertIsNone(MaterialInterface.learn(group, validation))


class MaterialIntegrationTest(unittest.TestCase):
    def test_only_displacements_are_refined(self):
        from normal_parts.materials import Materials

        y, x = np.indices((32, 48))
        model = Materials()
        model.parts = [np.ones_like(x, bool)]
        model.groups = [[x < 24, x >= 24]]
        model.masks = [*model.groups[0], ~model.parts[0]]
        model.shape = x.shape
        model.statistics = lambda image: np.ones((2, 6))
        model.classify = lambda image: np.stack(
            [x < image, x >= image, np.zeros_like(y)], axis=-1
        ).astype("f")
        normal = [22, 23, 24, 25, 26]
        model.calibrate(normal)
        original, events = model.predict(35)
        self.assertIn("displaced_boundary", events)
        model.calibrate(normal, learn_interface=True)
        refined, events = model.predict(35)
        self.assertEqual(events, ["shifted_interface"])
        np.testing.assert_array_equal(refined > 0.6, (x >= 26) & (x < 35))
        self.assertLess((refined > 0.6).sum(), (original > 0.6).sum())
        self.assertFalse(model.predict(35, relations=False)[1])
        self.assertFalse(model.predict(24)[1])
        model.calibrate(normal)
        np.testing.assert_array_equal(model.predict(35)[0], original)


class InterfaceArchiveTest(unittest.TestCase):
    def test_paired_refits(self):
        import json
        from pathlib import Path

        from normal_parts.benchmark import summarize

        root = Path(__file__).resolve().parents[1]
        old = json.loads(
            (root / "normal_parts_contrast_benchmark_results.json").read_text()
        )
        new = json.loads(
            (root / "normal_parts_material_interface_results.json").read_text()
        )
        self.assertEqual(new["options"], dict(old["options"], learn_interface=True))
        self.assertEqual(summarize(new["runs"]), new["summary"])
        runs = new["runs"]["breakfast_box"]
        self.assertEqual(set(runs), {"42", "7"})
        for seed, run in runs.items():
            previous = old["runs"]["breakfast_box"][seed]
            self.assertEqual(len(run["interfaces"]), 1)
            self.assertEqual(run["counts"].keys(), previous["counts"].keys())
            changed = set()
            for key, (hits, area, truth) in run["counts"].items():
                h, a, t = previous["counts"][key]
                self.assertEqual(t, truth)
                if (hits, area) != (h, a):
                    changed.add(key)
                    self.assertGreater(hits * (a + t), h * (area + truth))
            self.assertEqual(
                changed, {f"logical_anomalies/{i:03}" for i in [71, 73, 74, 76, 77, 80]}
            )
            self.assertEqual(
                run["results"]["structural_anomalies"],
                previous["results"]["structural_anomalies"],
            )
