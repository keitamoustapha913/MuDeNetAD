import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import change_regions as cr
from normal_parts.change_regions_results import compare, unpack


class RegionTests(unittest.TestCase):
    def test_find_two_achromatic_regions_and_ignore_single_pixel(self):
        field = np.zeros((80, 100), "f")
        field[10:55, 5:38] = 2
        field[20:77, 62:89] = 3
        field[3, 3] = 3
        masks = cr.regions(field)
        self.assertEqual(len(masks), 2)
        self.assertTrue(any(a[25, 20] for a in masks))
        self.assertTrue(any(a[50, 70] for a in masks))
        self.assertFalse(any(a[3, 3] for a in masks))
        self.assertEqual(cr.regions(np.zeros_like(field)), [])

    def test_repeated_estimate_ignores_center_and_preserves_rng(self):
        views = np.random.default_rng(42).integers(
            0, 256, (10, 12, 16, 3), dtype=np.uint8
        )
        state = torch.get_rng_state()
        original = torch.nn.Linear.forward
        centers = []

        def check(layer, x):
            if layer.in_features == 25:
                centers.append(bool(torch.any(x[:, 12])))
            return original(layer, x)

        with patch.object(torch.nn.Linear, "forward", check):
            first = cr.estimate(views, 7)
        self.assertTrue(centers)
        self.assertFalse(any(centers))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        np.testing.assert_array_equal(first, cr.estimate(views[..., ::-1], 7))

    def test_non_overlapping_training_pairs_required(self):
        with self.assertRaises(ValueError):
            cr.estimate(np.zeros((4, 16, 16, 3), "B"), 7)

    def test_reject_fragments_and_merged_regions(self):
        a = np.arange(20) < 10
        b = ~a
        self.assertEqual(cr.recurring([a, b], [a | b]), [])
        accepted = cr.recurring([a, b], [np.arange(20) < 9])
        self.assertEqual(len(accepted), 1)
        self.assertIs(accepted[0], a)

    def test_inactive_predictor_needs_no_original_archive(self):
        from pathlib import Path

        train = np.zeros((10, 80, 80, 3), "B")
        with (
            patch.object(cr, "load_normals", return_value=train),
            patch.object(cr, "stable", return_value=[]),
        ):
            inspect = cr.learn(Path("."), None, 42)
        prior = np.zeros((80, 80), bool)
        self.assertIs(inspect(None, None, prior), prior)

    def test_reject_disagreement_and_unjustified_selection(self):
        record = {
            "boxes": [[0, 0, 20, 20], [0, 30, 20, 20]],
            "scores": [[10, 12, 16], [15, 16, 16]],
            "index": 1,
            "record": {"42": {}},
        }
        self.assertEqual(unpack(record, record), (record["record"],) * 2)
        with self.assertRaises(ValueError):
            unpack(record, dict(record, index=0))
        bad = dict(record, index=0)
        with self.assertRaises(ValueError):
            unpack(bad, bad)
        bad = dict(record, scores=[[20, 20, 16], [1, 1, 16]])
        with self.assertRaises(ValueError):
            unpack(bad, bad)

    def test_replacement_does_not_inherit_removed_detections(self):
        base = {"a": (10, [[0, 0]]), "b": (10, [[2, 4]])}
        slit = {
            "42": {
                "limits": [0] * 6,
                "images": {"a": [10, [1, 0, 0, 0, 0, 0], [[[5, 7], [6, 9]], None]]},
            }
        }
        results = compare(base, slit, None, None, None, 42)
        self.assertEqual(results["a"][1], [[5, 7], [0, 0], [5, 7], [0, 0]])
        self.assertEqual(results["b"][1], [[2, 4]] * 4)
