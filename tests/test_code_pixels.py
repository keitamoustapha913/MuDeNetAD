import json
import unittest
from pathlib import Path

import numpy as np
import torch

from normal_parts.code_pixels import Support, bins, counts, fit_colors, table
from normal_parts.code_pixels_results import compare


class TestCodePixels(unittest.TestCase):
    def test_histograms_exclude_landmark_union(self):
        images = np.zeros((2, 6, 6, 3), np.uint8)
        images[0, :3, :3] = 255
        images[1] = 255
        points = np.array([[[1, 1], [1, 1]], [[0, 0], [6, 6]]])
        hist = counts(images, points, 2)
        self.assertEqual(hist[0, 0], 27)
        self.assertEqual(hist[0, -1], 0)
        self.assertEqual(hist[1, -1], 28)
        self.assertEqual(int(bins(images[1]).max()), 32767)
        weights = table(hist, np.array([[1.0, 0.0], [0.0, 1.0]]))
        np.testing.assert_allclose(
            weights[[0, 1, -1]], [[27 / 29, 0], [0, 0], [0, 28 / 30]]
        )

    def test_support_uses_validation(self):
        gate = Support.learn(np.array([[0, 1], [4, 5]]), np.array([[1, 1], [4, 3]]))
        self.assertTrue(gate.accepts(np.array([2, 1])))
        self.assertFalse(gate.accepts(np.array([2, 3])))

    def test_learn_from_outside_only(self):
        images = np.zeros((8, 12, 12, 3), np.uint8)
        images[::2] = 255
        images[:, 2:10, 2:10] = 127
        points = np.tile([[[6, 6]]], (8, 1, 1))
        z = np.tile([[1.0, 0.0], [-1.0, 0.0]], (4, 1))
        before = torch.random.get_rng_state()
        with torch.no_grad():
            net = fit_colors(images, points, 4, z, 42)
            pred = net(torch.tensor([[1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]])).numpy()
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        np.testing.assert_allclose(pred, z[:2], atol=0.05)

    def test_archive(self):
        root = Path(__file__).resolve().parents[1]
        baseline = json.loads(
            (root / "normal_parts_paired_code_results.json").read_text()
        )
        archive = json.loads(
            (root / "normal_parts_code_pixels_results.json").read_text()
        )
        self.assertEqual(set(archive), set(baseline))
        for name, runs in baseline.items():
            for seed, base in runs.items():
                results = compare(base, archive[name][seed])
                prior = results["footprint"]
                self.assertEqual(results["shuffled"], prior)
                self.assertEqual(results["neural_shuffled"], prior)
                if base["links"]:
                    supported = results["supported"]
                    self.assertGreater(supported["dice"], prior["dice"])
                    self.assertGreater(supported["mean"], prior["mean"])
                    self.assertEqual(supported["worse"], 0)
                    self.assertEqual(supported["clean"], prior["clean"])
