import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import live_composition_check as audit
from normal_parts import pose_support as sup


class SupportTests(unittest.TestCase):
    def setUp(self):
        image = np.zeros((100, 140, 3), "B")
        image[42:59, 40:100] = 200
        contours = np.array([[60, 16, 70, 50, 0, i] for i in range(3)], float)
        self.data = ([image], [contours], np.array([60.0]), None, None, 16.0)
        self.row = [(0, 3.0, np.array([40.0, 50.0]), np.array([1.0, 0.0]), None)]
        self.pair = {s: self.row for s in (42, 7)}

    def test_jittered_examples_need_complete_inventory(self):
        self.assertIsNone(sup.examples(self.data, (0, 1)))
        x, y = sup.examples(self.data, (0,))
        self.assertEqual(x.shape, (6, 17, 92))
        self.assertTrue(torch.all(y.sum(1) == 60))
        self.assertTrue(torch.equal(y, sup.examples(self.data, (0,))[1]))
        self.assertFalse(torch.equal(y, sup.examples(self.data, (0,), seed=7)[1]))

    def test_blurring_builds_paired_negatives(self):
        x, y = sup.examples(self.data, (0,))
        z, t = sup.training((x, y), "erase")
        self.assertTrue(torch.equal(t[: len(x)], y))
        self.assertEqual(t[len(x) :].sum(), 0)
        self.assertTrue(torch.equal(z[: len(x)], sup.detail(x)))
        self.assertLess(
            float(z[len(x) :].abs().mean()), float(z[: len(x)].abs().mean())
        )

    def test_split_rejects_reversed_or_constant_scores(self):
        self.assertIsNone(sup.separate([0.3, 0.4], [0.6, 0.7]))
        self.assertIsNone(sup.separate([0.5], [0.5]))
        self.assertAlmostEqual(sup.separate([0.7, 0.9], [0.1, 0.3]), 0.5)
        self.assertAlmostEqual(sup.separate([0.8, 0.85, 0.9], [0.1, 0.2, 0.91]), 0.5)

    def test_classification_can_change_length_but_keeps_origin_and_axis(self):
        model = sup.Support({42: None, 7: None}, {42: 0.6, 7: 0.7}, "erase")
        with patch.object(sup, "scores", return_value=np.array([[0.4, 0.8]])) as score:
            result = model.classify(self.data[0][0], self.pair, None, None)
            self.assertEqual(result[42][0][0], 1)
            self.assertIs(result[42][0][2], self.row[0][2])
            self.assertIs(result[7][0][3], self.row[0][3])
            score.return_value = np.array([[0.3, 0.65]])
            self.assertIsNone(model.classify(self.data[0][0], self.pair, None, None))

    def test_network_training_is_seeded_and_does_not_change_rng(self):
        train = sup.training(sup.examples(self.data, (0,)), "erase")
        state = torch.get_rng_state()
        nets = [sup.fit(train, 42, steps=2) for _ in range(2)]
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        results = [
            sup.scores(
                net, "erase", self.data[0][0][:, :, 0], self.row, self.data[2], 16
            )
            for net in nets
        ]
        self.assertEqual(results[0].shape, (1, 1))
        np.testing.assert_array_equal(*results)

    def test_replay_replaces_only_the_accepted_records(self):
        rows = {"group": {"a": (7, [[3, 5]]), "b": (0, [[0, 0]])}}
        counts = {"42": [7, 5, 6], "7": [7, 6, 6]}
        with patch.object(
            audit, "read", return_value={"group": {"erase": {"images": {"a": counts}}}}
        ):
            updated = audit.support_rows(rows, 7)["group"]
            self.assertEqual(updated["a"][1][-1], [6, 6])
            self.assertEqual(updated["b"][1][-1], [0, 0])
            counts["42"][1] = 8
            with self.assertRaises(ValueError):
                audit.support_rows(rows, 7)

    def test_learned_surplus_can_replace_contour_labels(self):
        from collections import Counter
        from types import SimpleNamespace
        from unittest.mock import Mock

        from normal_parts import pose_surplus

        poses = [
            (k, 1.0, np.array([5.0, y]), np.array([1.0, 0.0]), None)
            for k, y in [(0, 10), (0, 30), (1, 50)]
        ]
        original = {s: poses for s in (42, 7)}
        changed = {s: [poses[0], (1, *poses[1][1:]), poses[2]] for s in (42, 7)}
        model = SimpleNamespace(sizes=np.array([20.0, 30.0]), span=6.0)
        revision = SimpleNamespace(
            model=model,
            direction=SimpleNamespace(orient=lambda image, row: row),
            offset=None,
        )
        verifier = Mock()
        verifier.classify.return_value = changed
        detector = pose_surplus.Surplus(
            revision, Counter([0, 1]), [np.full(8, 6.0)] * 2, 0.0, verifier
        )
        with patch.object(
            pose_surplus.extent_sets, "proposals", side_effect=AssertionError
        ):
            mask = detector.candidates(self.data[0][0], original)[42]
            self.assertFalse(mask[10, 12])
            self.assertTrue(mask[30, 12] and mask[50, 12])
            verifier.classify.return_value = None
            self.assertEqual(detector.candidates(self.data[0][0], original), {})

    def test_adjacent_views_change_the_input_only(self):
        clean, truth = sup.examples(self.data, (0,))
        for side in (-1, 1):
            shifted, target = sup.examples(self.data, (0,), side=side)
            self.assertTrue(torch.equal(target, truth))
            self.assertFalse(torch.equal(clean, shifted))

    def test_side_calibration_uses_the_stronger_neighbor(self):
        x = torch.ones((3, 17, 14))
        y = torch.ones((3, 14))

        def net(a):
            return a[:, :1] * 10

        cut = sup.side_threshold(net, (x, y), [-x, torch.zeros_like(x)])
        self.assertAlmostEqual(cut, 5 / 6, places=4)
        self.assertIsNone(sup.side_threshold(net, (x, y), [-x, x]))

    def test_selection_uses_absolute_length_error(self):
        from types import SimpleNamespace

        x = torch.ones((3, 17, 14))
        y = torch.ones((3, 14))
        revision = SimpleNamespace(model=SimpleNamespace(inventory=(0,)))
        raw = sup.Support({42: lambda a: a[:, :1] * 10}, {42: 0.99}, "raw")
        texture = sup.Support({42: lambda a: a[:, :1] * 0}, {42: 0.6}, "erase")
        with (
            patch.object(sup, "controls_for", side_effect=[(x, y), (-x, y), (-x, y)]),
            patch.object(sup.Support, "learn", side_effect=[raw, texture]),
        ):
            chosen = sup.Support.select(revision, None, [], [])
            self.assertIs(chosen, raw)
            self.assertLess(chosen.errors["raw"], chosen.errors["erase"])
            self.assertLess(chosen.limits[42], 0.99)
        with (
            patch.object(sup, "controls_for", return_value=(x, y)),
            patch.object(sup.Support, "learn", side_effect=[None, texture]),
        ):
            self.assertIs(sup.Support.select(revision, None, [], []), texture)
