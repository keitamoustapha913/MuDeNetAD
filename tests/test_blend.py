import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.blend import Blend, Population
from normal_parts.blend_results import replay


class MixtureTests(unittest.TestCase):
    def test_equal_areas_different_mixtures(self):
        # Eight recurring appearances, one replaced without changing total area.
        rng = np.random.default_rng(42)
        anchors = np.eye(8).repeat(100, axis=0)
        photos = [
            (anchors + rng.normal(0, 0.01, anchors.shape)).astype("f") for _ in range(6)
        ]
        with torch.random.fork_rng(devices=[]):
            pop = Population(photos[:5], photos[5:], 42)
        self.assertTrue((pop.ratios(photos[5]) >= 1).all())
        changed = photos[5].copy()
        changed[:100] = changed[100:200]
        amount, hard, soft = pop.ratios(changed)
        self.assertEqual(amount, 1)
        self.assertLess(hard, 0.5)
        self.assertLess(soft, 0.5)

    def test_unchanged_when_no_subdivision(self):
        model = SimpleNamespace(parents=[0, 1], prob=Mock())
        detector = Blend(model, [], [], 42)
        prior = np.zeros((8, 8), bool)
        self.assertIs(detector.predict(None, prior), prior)
        model.prob.assert_not_called()

    def test_only_selected_material_is_mapped_back(self):
        detector = Blend(SimpleNamespace(parents=[]), [], [], 7)
        detector.populations = {0: Mock(), 1: Mock()}
        detector.populations[0].ratios.return_value = [1, 1, 0.4]
        detector.populations[1].ratios.return_value = [1, 1, 0.5]
        mask = np.eye(2, dtype=bool)
        detector.patches = Mock(return_value=({0: None, 1: None}, {0: mask, 1: ~mask}))
        prior = np.zeros((8, 8), bool)
        out = detector.predict(np.zeros((8, 8, 3)), prior)
        np.testing.assert_array_equal(out, mask.repeat(4, 0).repeat(4, 1))
        self.assertIs(detector.predict(None, out), out)

    def test_replay_checks_coverage_and_keeps_nonempty_masks(self):
        rows = {"a": {"x": [10, 0, 0], "y": [10, 0, 1]}, "b": {}}
        data = {"a": {k: [10, {"full": [9, 11]}] for k in rows["a"]}}
        result = replay(rows, data, {"a"})
        self.assertEqual(result["a"], {"x": [10, 9, 11], "y": [10, 0, 1]})
        with self.assertRaises(ValueError):
            replay(rows, data, {"a", "b"})
        del data["a"]["x"]
        with self.assertRaises(ValueError):
            replay(rows, data, {"a"})
