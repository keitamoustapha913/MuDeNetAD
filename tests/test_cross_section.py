import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.benchmark import summarize
from normal_parts.cross_section import (
    CrossSection,
    SectionDamage,
    predict,
    profiles,
    project,
    reference,
)


class SectionTests(TestCase):
    def test_reference_excludes_query_even_with_ties(self):
        rng = np.random.default_rng(42)
        for n in range(2, 12):
            data = rng.integers(0, 4, (n, 5, 3)).astype("f")
            expected = [np.median(np.delete(data, i, 0), 0) for i in range(n)]
            np.testing.assert_array_equal(reference(data), expected)

    def test_hidden_colors_cannot_reach_network(self):
        obs = np.arange(90, dtype="uint8").reshape(6, 5, 3)
        for whole in (False, True):
            changed = obs.copy()
            changed[2, slice(None) if whole else 3] = 255
            net = Mock(return_value=torch.zeros(1, 6))
            for array in (obs, changed):
                predict(
                    net,
                    torch.from_numpy(profiles(array)[2:3]),
                    torch.tensor([3]),
                    5,
                    whole,
                )
            first, second = net.call_args_list
            torch.testing.assert_close(first.args[0], second.args[0])

    def test_calibration_and_seed(self):
        rng = np.random.default_rng(42)
        data = rng.integers(0, 256, (4, 15, 5, 3), dtype="uint8")
        for whole in (False, True):

            def fit(whole=whole):
                return CrossSection.learn(
                    list(data[:3]), list(data[3:]), 7, steps=2, whole=whole
                )

            a, b = fit(), fit()
            self.assertEqual(a.limit, b.limit)
            self.assertEqual(a.limit, max(a.field(row).max() for row in data))
            for row in data:
                self.assertIsNone(a.localize(row))
                scores = a.field(row)
                if whole:
                    np.testing.assert_array_equal(scores[:, 0], scores[:, -1])
                else:
                    self.assertFalse(scores[:, [0, -1]].any())

    def test_only_connected_support_grows(self):
        model = CrossSection(None, 5, False, 4, 2)
        field = np.zeros((10, 5), "f")
        field[2:4, 1] = 3
        field[3, 2] = 5
        field[7, 1] = 3
        with patch.object(model, "field", return_value=field):
            self.assertEqual(model.localize(None).sum(), 3)

    def test_projection_clips_outside_and_reverses_rotation(self):
        path = np.array([0, 2, 3])
        field = np.eye(3, dtype=bool)
        mask = project((4, 7), 2, path, field)
        self.assertEqual(mask.sum(), 1)
        self.assertTrue(mask[2, 3])
        pair = SimpleNamespace(endpoints=SimpleNamespace(vertical=True))
        whole = Mock(whole=True)
        whole.localize.return_value = field
        row = (2, path, np.zeros((3, 3, 3)))
        with patch("normal_parts.cross_section.span", return_value=row):
            actual, event = SectionDamage(None, whole).predict(
                pair, np.zeros((7, 4, 3))
            )
        self.assertEqual(event, "whole_section")
        np.testing.assert_array_equal(actual, np.rot90(mask, -1))


class SectionBenchmarkTests(TestCase):
    def test_paired_refits(self):
        root = Path(__file__).resolve().parents[1]
        baseline = json.loads(
            (root / "normal_parts_view_benchmark_results.json").read_text()
        )
        archive = json.loads((root / "normal_parts_section_results.json").read_text())
        self.assertEqual(
            archive["options"], {**baseline["options"], "learn_sections": True}
        )
        self.assertEqual(summarize(archive["runs"]), archive["summary"])
        product = "splicing_connectors"
        records = archive["runs"][product]
        self.assertEqual(set(records), {"42", "7"})
        for seed, new in records.items():
            old = baseline["runs"][product][seed]
            self.assertEqual(set(new["sections"]), {"local", "whole"})
            self.assertEqual(new["counts"].keys(), old["counts"].keys())
            changed = {k for k, v in new["counts"].items() if v != old["counts"][k]}
            self.assertEqual(
                changed, {f"structural_anomalies/{i:03}" for i in (1, 4, 10)}
            )
            group = "structural_anomalies"
            before, after = old["results"][group], new["results"][group]
            self.assertEqual(before["zero_overlap"] - after["zero_overlap"], 3)
            self.assertGreater(
                after["macro_anomaly_dice"], before["macro_anomaly_dice"]
            )
            self.assertTrue(all(v["passed"] for v in new["results"].values()))
