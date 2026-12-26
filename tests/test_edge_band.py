import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.edge_band import snap
from normal_parts.edge_band_results import corrected
from normal_parts.edge_progress import protect
from normal_parts.edge_teacher import EdgeInspector, correct


class EdgeTest(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((64, 64, 3), np.uint8)
        self.image[20:40, 20:40] = 220
        self.mask = np.zeros((64, 64), bool)
        self.mask[20:40, 21:41] = True

    def test_move_toward_contrast_without_replacing_interior(self):
        result = snap(self.image, self.mask, 2)
        self.assertTrue(result[30, 20])
        self.assertFalse(result[30, 40])
        self.assertTrue(result[23:37, 24:38].all())
        self.assertFalse(result[:18].any())
        self.assertFalse(self.mask[30, 20])

    def test_no_anchor(self):
        for m in (
            np.zeros_like(self.mask),
            np.ones_like(self.mask),
            np.eye(64, dtype=bool),
        ):
            np.testing.assert_array_equal(snap(self.image, m, 2), m)

    def test_change_only_confident_disagreements(self):
        proposal = self.mask.copy()
        proposal[30:32, 20] = True
        proposal[30:32, 40] = False
        with patch("normal_parts.edge_teacher.snap", return_value=proposal):
            net = Mock(return_value=torch.tensor([[6.0], [-6.0], [1.0], [-1.0]]))
            result = correct(net, self.image, self.mask)
        np.testing.assert_array_equal(result[30], proposal[30])
        np.testing.assert_array_equal(result[31], self.mask[31])

    def test_inventory_protected(self):
        prior, inventory, net = Mock(), Mock(), Mock()
        prior.predict.return_value = self.mask
        inventory.predict.return_value = self.mask
        self.assertIs(
            EdgeInspector(prior, inventory, net).predict(self.image), self.mask
        )
        net.assert_not_called()
        a, b = [5, 3, 6], [5, 4, 5]
        self.assertEqual(
            protect({"a": a, "b": a}, {"a": b, "b": b}, {"a": a, "b": [5, 0, 0]}),
            {"a": a, "b": b},
        )
        with self.assertRaises(ValueError):
            protect({"a": a}, {"a": b}, {})

    def test_nested_counts(self):
        self.assertEqual(corrected([10, 5, 8], [10, 7, 11], [10, 4, 6]), [10, 6, 9])
        with self.assertRaises(ValueError):
            corrected([10, 5, 8], [10, 7, 9], [10, 4, 6])


class PairTest(unittest.TestCase):
    def test_ceiling_on_disagreement(self):
        from normal_parts.paired_boundaries import analyze

        key = "structural_anomalies/a"
        clean = "good/a"
        logical = "logical_anomalies/b"
        a = {key: [8, 5, 7], clean: [0, 0, 1], logical: [1, 1, 1]}
        b = {key: [8, 6, 9], clean: [0, 0, 0], logical: [1, 1, 1]}
        same = {key: [8, 4, 5], clean: [0, 0, 0], logical: [1, 1, 1]}
        reports = analyze({"42": a, "7": b}, same)
        self.assertAlmostEqual(
            reports["oracle"]["structural_anomalies"]["dice"], 1400 / 16
        )
        self.assertEqual(reports["union"]["clean"], 1)
        self.assertEqual(reports["intersection"]["clean"], 0)
