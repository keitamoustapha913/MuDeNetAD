import unittest

import numpy as np
import torch

from normal_parts.axis_balance import encode, intervals, outline
from normal_parts.axis_correction import IntervalNet


class AxisTests(unittest.TestCase):
    def test_patch_normalization(self):
        samples = np.random.default_rng(42).integers(
            0, 160, (4, 2, 49, 106), dtype=np.uint8
        )
        x = encode(samples)
        self.assertEqual(tuple(x.shape), (4, 2, 16, 16))
        torch.testing.assert_close(x, encode(samples + 30), atol=2e-5, rtol=2e-5)

    def test_assignment_tie(self):
        expected = np.array([50, 80])
        self.assertEqual(intervals(np.array([79, 52]), expected, 4), [])
        self.assertCountEqual(
            intervals(np.array([50, 50]), expected, 4), [(0, 50, 80), (1, 50, 80)]
        )
        self.assertEqual(intervals(np.array([30, 50]), expected, 4), [(0, 30, 80)])

    def test_projection_clips_boundary(self):
        y, x = np.indices((20, 30))
        grid = np.stack([x, y], -1)[None]
        mask = outline((20, 30), grid, (2, 6, 10, 5), [(0, 20, 30)])
        self.assertTrue(mask[7, 29])
        self.assertFalse(mask[7, 19])
        self.assertFalse(mask[0].any())

    def test_learn_ambiguous_and_unique_repairs(self):
        normal = np.array([[50, 80]] * 100)
        model = IntervalNet.learn(normal, 106, 42)
        self.assertEqual(model.intervals([50, 80]), [])
        self.assertEqual(model.intervals([80, 50]), [])
        self.assertEqual({i for i, a, b in model.intervals([50, 50])}, {0, 1})
        missing = model.intervals([30, 50])
        self.assertEqual(len(missing), 1)
        self.assertEqual(missing[0][0], 0)
        self.assertAlmostEqual(missing[0][1], 30, delta=4)
        self.assertAlmostEqual(missing[0][2], 80, delta=4)
        self.assertEqual(model.intervals([50, 30]), [(1, *missing[0][1:])])
        self.assertAlmostEqual(model.intervals([30, 80])[0][2], 50, delta=4)


class RankTests(unittest.TestCase):
    def test_scorer_excludes_distant_pixels(self):
        from normal_parts.axis_rank import options

        image = np.zeros((480, 640, 3), np.uint8)
        row = np.float32([[150, 240], [400, 240]])
        before = options(image, row, 20, 55)
        image[235:245, 295:305] = 255
        after = options(image, row, 20, 55)
        torch.testing.assert_close(before[0][0], after[0][0])
        self.assertTrue(after[1][0].any())
        self.assertEqual(after[0].shape, (2, 120, 7, 16))

    def test_partner_input_and_query_permutation(self):
        from normal_parts.axis_correction import IntervalNet

        pairs = torch.tensor([[32, 54], [32, 80]])
        position = torch.full_like(pairs, 62)
        scores = IntervalNet(106, False)(pairs, position)
        self.assertEqual(scores[0, 0], scores[1, 0])
        model = IntervalNet(106, True)
        torch.testing.assert_close(
            model(pairs, position).flip(1), model(pairs.flip(1), position)
        )


class AxisArchiveTests(unittest.TestCase):
    def test_changed_pixel_counts(self):
        import json
        from pathlib import Path

        from normal_parts.logical_scan_results import summarize

        root = Path(__file__).resolve().parents[1]
        previous = json.loads(
            (root / "normal_parts_set_balance_results.json").read_text()
        )
        archive = json.loads(
            (root / "normal_parts_axis_balance_results.json").read_text()
        )
        self.assertEqual(archive.keys(), previous.keys())
        for seed, run in archive.items():
            prior = {
                k: [t, *m.get("restore", [0, 0])]
                for k, (t, m) in previous[seed]["images"].items()
            }
            self.assertEqual(run["changes"].keys(), run["reports"].keys())
            self.assertLess(
                run["fit"]["normal"]["held_spread"],
                run["fit"]["shuffled"]["held_spread"],
            )
            for mode, changes in run["changes"].items():
                for key, (t, h, p) in changes.items():
                    self.assertEqual(prior[key], [t, 0, 0])
                    self.assertTrue(p > 0 and 0 <= h <= min(t, p))
                self.assertEqual(summarize(prior | changes), run["reports"][mode])
