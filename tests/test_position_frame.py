"""Check displacement sign, support restrictions, and learned correlation."""

import unittest

import numpy as np
import torch

from normal_parts.frame_offset import FrameOffset
from normal_parts.position_frame import PositionFrame, descriptor, peak


class TestPositionFrame(unittest.TestCase):
    def test_signed_search(self):
        for h, w in ((24, 32), (25, 33)):
            response = np.zeros((h, w), "f")
            np.testing.assert_array_equal(peak(response, bounded=False), [0, 0])
            response[-2, 4] = 2
            response[1, -9] = 3
            np.testing.assert_array_equal(peak(response), [16, -8])
            np.testing.assert_array_equal(peak(response, bounded=False), [-36, 4])

    def test_direct_and_frequency_correlations(self):
        rng = np.random.default_rng(42)
        images = rng.integers(0, 256, (6, 52, 68, 3), dtype="B")
        state = torch.get_rng_state()
        model = PositionFrame.learn(images, 7, steps=6)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        actual = model.response(images[0])
        kernel = torch.fft.irfft2(model.kernel.conj(), s=actual.shape)
        sample = torch.from_numpy(descriptor(images[0]))
        with torch.no_grad():
            encoded = model.net((sample - model.mean) / model.scale).permute(2, 0, 1)
        for y, x in ((0, 0), (-2, 3), (4, -4)):
            expected = (encoded * torch.roll(kernel, (y, x), (1, 2))).sum().item()
            self.assertAlmostEqual(expected, actual[y, x], delta=0.001)
        original = FrameOffset.learn(images)
        for im in images:
            np.testing.assert_array_equal(
                original.estimate(im), peak(original.response(im), bounded=False)
            )
        with self.assertRaises(ValueError):
            model.estimate(images[0, :-4])

    def test_recover_shift_from_repeated_layout(self):
        rng = np.random.default_rng(3)
        base = np.repeat(
            np.repeat(rng.integers(0, 256, (20, 24, 3), dtype="B"), 4, 0), 4, 1
        )
        images = np.stack([base] * 8)
        model = PositionFrame.learn(images, 42, steps=60)
        for xy in [(0, 0), (8, -4), (-12, 8)]:
            moved = np.roll(base, xy[::-1], axis=(0, 1))
            np.testing.assert_array_equal(model.estimate(moved), xy)
        with self.assertRaises(ValueError):
            PositionFrame.learn([], 42)

    def test_policy_executes_selected_estimator(self):
        from unittest.mock import Mock

        from normal_parts.position_frame import FramePolicy

        ridge, neural = Mock(), Mock()
        response = np.zeros((24, 32), "f")
        response[1, 2] = 3
        ridge.response.return_value = response
        errors = {"prior": 1.0, "bounded": 1.0, "neural": 2.0}
        policy = FramePolicy(ridge, neural, errors)
        im = object()
        self.assertIs(policy.estimate(im), ridge.estimate.return_value)
        errors["bounded"] = 0.9
        np.testing.assert_array_equal(policy.estimate(im), [8, 4])
        errors["neural"] = 0.8
        self.assertIs(policy.estimate(im), neural.estimate.return_value)
        with self.assertRaises(ValueError):
            FramePolicy.fit([], [], 42)

    def test_archive_matches_prior_pixel_counts(self):
        import json
        from pathlib import Path

        from normal_parts.position_frame_results import load_archive, summarize

        def load(label):
            path = (
                Path(__file__).resolve().parents[1]
                / f"normal_parts_{label}_results.json"
            )
            return json.loads(path.read_text())

        data = load_archive(
            Path(__file__).resolve().parents[1]
            / "normal_parts_position_frame_results.json.xz"
        )
        old = load("role_scan")
        full = load("composition_benchmark")["runs"]
        self.assertEqual(data.keys(), full.keys())
        results = summarize(data)
        for product, runs in data.items():
            self.assertEqual(set(runs), {"42", "7"})
            for seed, r in runs.items():
                reference = old[product][seed]
                expected = min(("prior", "bounded", "neural"), key=r["validation"].get)
                self.assertEqual(r["selected"], expected)
                counts = full[product][seed]["counts"]
                self.assertEqual(r["images"].keys(), counts.keys())
                for condition, summary in results[product][seed].items():
                    self.assertEqual(summary["selected"], summary[expected])
                    self.assertEqual("dice" in summary["selected"], reference["usable"])
                    for key, v in r["images"].items():
                        z = v[condition]
                        if condition == "original":
                            self.assertEqual(z["truth"], counts[key][2])
                        if reference["usable"]:
                            item = reference[condition]["images"][key]
                            self.assertEqual(item["foreground"], z["truth"])
                            self.assertEqual(
                                item.get("spatial", [0, 0])[:2],
                                z["prior"][2:] or [0, 0],
                            )
        for seed in ("42", "7"):
            for condition in ("original", "shifted"):
                rows = [runs[seed][condition] for runs in results.values()]

                def mean(metric, method, rows=rows):
                    return np.mean(
                        [r[method][metric] for r in rows if metric in r[method]]
                    )

                self.assertLess(mean("rmse", "selected"), mean("rmse", "bounded"))
                self.assertGreater(mean("dice", "selected"), mean("dice", "prior"))

    def test_paired_resampling(self):
        from normal_parts.position_frame_results import resample

        examples = {}
        for group in ("good", "logical_anomalies", "structural_anomalies"):
            row = {
                "truth": int(group != "good"),
                "bounded": [4, 0],
                "prior": [4, 0],
                "neural": [0, 0],
            }
            if group == "logical_anomalies":
                row["neural"].extend([1, 1])
            examples[group + "/000"] = {
                "original": row,
                "shifted": row,
                "delta": [0, 0],
            }
        record = {
            "selected": "neural",
            "images": examples,
            "limits": {"original": {"prior": 0}, "shifted": {"prior": 0}},
        }
        data = {"sample": {"7": record, "42": record}}
        result = resample(data, draws=8)
        self.assertEqual(result["shifted_rmse_vs_bounded"], [-4.0, -4.0])
        self.assertEqual(result["original_dice_vs_prior"], [1.0, 1.0])
        with self.assertRaises(ValueError):
            resample(data, draws=0)
