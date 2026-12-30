import unittest

import numpy as np
import torch

from normal_parts.paired_code import PairedCode, fit_pair, reliable
from normal_parts.paired_code_results import summarize


class TestPairedCode(unittest.TestCase):
    def test_paired_training(self):
        x = np.tile(np.eye(3, dtype="f"), (16, 16))
        y = x[:, ::-1].copy()
        before = torch.random.get_rng_state()
        a, b = fit_pair(x, y, 42)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        with torch.no_grad():
            scores = (a(x) @ b(y).T).numpy()
        self.assertTrue(reliable(scores)[0])
        self.assertFalse(reliable(np.roll(scores, 1, axis=0))[0])
        self.assertFalse(reliable(np.ones_like(scores))[0])

    def test_reorder(self):
        class Constant:
            def __init__(self, value):
                self.value = value

            def __call__(self, x):
                return torch.tensor([[self.value]])

        model = PairedCode(
            np.array([[5, 5], [15, 15]]),
            3,
            {0: (Constant(1), Constant(-1)), 1: (Constant(1), Constant(1))},
            [],
        )
        row = np.array([[16, 15, 1], [4, 5, 1], [12, 3, 0]])
        result = model.conflicts(np.zeros((20, 20, 3), np.uint8), row)
        self.assertEqual(list(result), [0])
        np.testing.assert_array_equal(result[0], [4, 5])

    def test_counts(self):
        rows = {
            "good/1": [0, 0, 0, 0, 2, []],
            "logical_anomalies/2": [6, 2, 4, 5, 8, [0]],
            "structural_anomalies/3": [5, 0, 0, 0, 5, [1]],
        }
        self.assertEqual(summarize(rows, False)["dice"], 40)
        self.assertEqual(
            summarize(rows, True),
            {"dice": 62.5, "mean": 71.43, "overlap": 1, "clean": 1, "structural": 1},
        )
        rows["logical_anomalies/2"][4] = 5
        with self.assertRaises(ValueError):
            summarize(rows, True)


class ArchiveTest(unittest.TestCase):
    def test_vacancy_and_controls(self):
        import json
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        from normal_parts.position_frame_results import load_archive

        frames = load_archive(root / "normal_parts_position_frame_results.json.xz")
        codes = json.loads((root / "normal_parts_paired_code_results.json").read_text())
        self.assertEqual(set(codes), set(frames))
        for product, runs in frames.items():
            for seed, frame in runs.items():
                record = codes[product][seed]
                self.assertEqual(record["control"], [])
                for key in ("evidence", "shuffled"):
                    kept = [
                        i
                        for i, (minimum, median) in enumerate(record[key])
                        if median < 0 and minimum > -median
                    ]
                    self.assertEqual(
                        kept, record["links" if key == "evidence" else "control"]
                    )
                images = record["images"]
                if not frame["limits"]["original"]:
                    self.assertFalse(images)
                    continue
                self.assertEqual(set(images), set(frame["images"]))
                for name, (t, h, p, a, b, links) in images.items():
                    source = frame["images"][name]["original"]
                    self.assertEqual(t, source["truth"])
                    self.assertEqual([h, p], source[frame["selected"]][2:] or [0, 0])
                    self.assertTrue(set(links) <= set(record["links"]))
                    if not links:
                        self.assertEqual((h, p), (a, b))
                before, after = (summarize(images, v) for v in (False, True))
                if record["links"]:
                    for key in ("dice", "mean", "overlap"):
                        self.assertGreater(after[key], before[key])
                    self.assertEqual(before["clean"], after["clean"])
