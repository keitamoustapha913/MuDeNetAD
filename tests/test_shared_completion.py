import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.set_completion import hide_one
from normal_parts.shared_completion import LayoutAttention, LayoutMemory, training
from normal_parts.shared_completion_check import run


def layouts():
    z = np.random.default_rng(42).normal(size=(48, 1, 2))
    return np.array([[10, 10], [100, 10], [80, 90]]) + z * np.array(
        [[1, 1], [2, 1], [-3, 1]]
    )


class CompletionTests(unittest.TestCase):
    def test_only_visible_parts_in_query(self):
        points = layouts()
        memory = LayoutMemory.learn(points[:30])
        a = memory.query(points[30:, :2])
        points[30:, 2] = 1e6
        b = memory.query(points[30:, 1::-1])
        torch.testing.assert_close(a.features, b.features)
        np.testing.assert_array_equal(a.linear, b.linear)
        np.testing.assert_allclose(a.centers, np.tile(memory.centers[2], (18, 1)))

    def test_shuffling_keeps_marginals_but_breaks_dependency(self):
        points = layouts()
        a, b = [LayoutMemory.learn(points, shuffle=k) for k in (None, 42)]
        np.testing.assert_array_equal(a.centers, b.centers)
        np.testing.assert_allclose(
            np.sort(a.layouts, axis=0), np.sort(b.layouts, axis=0)
        )
        v, t = hide_one(points)
        self.assertLess(
            np.linalg.norm(a.query(v).linear - t),
            np.linalg.norm(b.query(v).linear - t) / 3,
        )

    def test_attention_reordering(self):
        d = training(layouts())
        net = LayoutAttention.fit([d], 7, steps=4)
        x, v, _ = d
        torch.testing.assert_close(net(x, v), net(x.flip(1), v.flip(1)))
        self.assertEqual(len(x), 16 * 3)
        self.assertEqual(x.shape[1], 32)

    def test_deterministic_multi_product_fit(self):
        x = layouts()
        data = [training(x), training(x[:, :2])]
        q = LayoutMemory.learn(x).query(x[:, :2])
        state = torch.get_rng_state()
        predictions = [
            LayoutAttention.fit(data, 42, steps=8).predict(q) for _ in range(2)
        ]
        torch.testing.assert_close(torch.get_rng_state(), state)
        np.testing.assert_array_equal(*predictions)
        np.testing.assert_allclose(q.kernel(0), q.centers, atol=1e-5)

    def test_incomplete_or_invalid_queries(self):
        x = layouts()
        model = LayoutMemory.learn(x)
        for v in (x, x[:, :1], x[:0, :2], np.full_like(x[:, :2], np.nan)):
            with self.assertRaises(ValueError):
                model.query(v)

    def test_held_product_is_not_in_attention_training(self):
        roots = [Path(n) for n in ("a", "b", "c")]
        rows = [{"train": np.full((6, 3, 3), i)} for i in range(3)]
        with (
            patch(
                "normal_parts.shared_completion_check.training",
                side_effect=lambda x: x[0, 0, 0],
            ),
            patch.object(LayoutAttention, "fit") as fit,
            patch("normal_parts.shared_completion_check.evaluate"),
        ):
            run(roots, 42, rows)
        self.assertEqual(
            [x.args[0] for x in fit.call_args_list], [[0, 1, 2], [1, 2], [0, 2], [0, 1]]
        )

    def test_only_confirmed_existing_vacancies(self):
        from normal_parts.contextual_vacancy import replace_vacancy

        self.assertTrue(replace_vacancy(3, 0.2, 0.4, (0.3, 0.5)))
        self.assertFalse(replace_vacancy(0, 0.2, 0.4, (0.3, 0.5)))
        self.assertFalse(replace_vacancy(3, 0.3, 0.4, (0.3, 0.5)))
        self.assertFalse(replace_vacancy(3, 0.2, 0.5, (0.3, 0.5)))

    def test_vacancy_denominator_keeps_rejected_proposals(self):
        from normal_parts.shared_completion_results import measure

        data = {
            "limits": {"held": 0.5},
            "images": {
                "logical_anomalies/a": [5, {"held": [5, 5, 0.1]}],
                "logical_anomalies/b": [5, {"held": [5, 5, 0.5]}],
                "good/a": [0, {"held": [0, 4, 0.2]}],
            },
        }
        scores = measure(data, "held")
        self.assertEqual(scores["mean"], 50.0)
        self.assertEqual(scores["alarms"]["good"], 1)
        self.assertEqual(scores["logical_candidates"], 2)
        self.assertAlmostEqual(scores["pooled"], 200 / 3)

    def test_full_replay(self):
        from normal_parts.contextual_vacancy_results import run as replay

        report = replay(Path(__file__).resolve().parents[1])
        for checks in report["trials"]["breakfast_box"].values():
            before = checks["center"]["metrics"]
            after = checks["shared"]["metrics"]
            self.assertEqual(before["clean"], after["clean"])
            self.assertEqual(
                before["structural_anomalies"], after["structural_anomalies"]
            )
            self.assertGreater(
                after["logical_anomalies"]["dice"], before["logical_anomalies"]["dice"]
            )
            self.assertEqual(len(checks["shared"]["changes"]), 4)
        for pairs in report["products"].values():
            for metrics in pairs.values():
                for group in ("logical_anomalies", "structural_anomalies", "combined"):
                    self.assertTrue(metrics[group]["passed"])
