import copy
import json
import unittest
from pathlib import Path

import numpy as np
import torch

from normal_parts.shared_completion import LayoutMemory
from normal_parts.soft_layout import OccupancyNet, choose, confirmed, evidence, examples
from normal_parts.soft_layout_results import audit, run


class SoftLayoutTest(unittest.TestCase):
    def setUp(self):
        centers = np.array([[10, 10], [80, 10], [10, 80]])
        self.points = centers + np.random.default_rng(42).normal(size=(30, 3, 2))
        self.memory = LayoutMemory.learn(self.points)

    def test_removal(self):
        x = self.points[:, :2]
        data = evidence(self.memory, x)
        np.testing.assert_allclose(data.hard(), self.points[:, 2], atol=4)
        torch.testing.assert_close(data.occupancy().sum(1), torch.full((30,), 2.0))
        for guess in [data.prior(), data.hard()]:
            np.testing.assert_allclose(guess, data.hard(), atol=1e-4)

    def test_disjoint_training(self):
        original, y = examples(self.points)
        changed = self.points.copy()
        changed[20:, 0] += 3
        updated, z = examples(changed)
        torch.testing.assert_close(original.features[::3], updated.features[::3])
        torch.testing.assert_close(original.predictions[::3], updated.predictions[::3])
        self.assertFalse(torch.equal(y, z))

    def test_order_and_repeatability(self):
        sets = [examples(self.points), examples(self.points[:, :2])]
        first = OccupancyNet.fit(sets, 7, steps=10)
        second = OccupancyNet.fit(sets, 7, steps=10)
        a = evidence(self.memory, self.points[:, :2])
        b = evidence(self.memory, self.points[:, 1::-1].copy())
        np.testing.assert_array_equal(first.predict(a), second.predict(a))
        np.testing.assert_allclose(first.predict(a), first.predict(b), atol=1e-5)

    def test_requires_single_deletion(self):
        for x in (self.points, self.points[:, :1], self.points[:, :2] * np.nan):
            with self.assertRaises(ValueError):
                evidence(self.memory, x)

    def test_choice_excludes_controls(self):
        self.assertEqual(
            choose({"typical": 1, "mass": 1, "net": 2, "held": 0}), "typical"
        )
        self.assertEqual(
            choose({"typical": 2, "mass": 1, "net": 0.5, "linear": 0}), "net"
        )

    def test_fallback_requires_independent_confirmation(self):
        limits = {"typical": 0.4, "mass": 0.3}
        for a, b, want in ((0.1, 0.2, "typical"), (0.4, 0.2, "mass"), (0.5, 0.3, None)):
            self.assertEqual(
                confirmed("typical", {"typical": a, "mass": b}, limits), want
            )

    def test_archive(self):
        result = run(Path("."))
        for products in result.values():
            self.assertEqual(len(products), 5)
            self.assertEqual(sum("masks" in p for p in products.values()), 4)
            pins = products["pushpins"]
            self.assertLess(pins["errors"][pins["choice"]], pins["errors"]["linear"])

    def test_changed_control(self):
        def read(name):
            return json.loads(Path(f"normal_parts_{name}_results.json").read_text())[
                "42"
            ]["pushpins"]

        original = read("shared_completion")
        record = read("soft_layout")
        broken = copy.deepcopy(record)
        broken["vacancy"]["images"].popitem()
        with self.assertRaises(ValueError):
            audit(broken, original)
        record["good"]["errors"]["linear"] += 1
        with self.assertRaises(ValueError):
            audit(record, original)
