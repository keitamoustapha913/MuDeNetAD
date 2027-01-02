import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.shared_dense_attention import fields, regions
from normal_parts.shared_dense_group_check import agreement, rmse
from normal_parts.shared_dense_regions import indices
from normal_parts.shared_dense_regions import partition as cluster
from normal_parts.shared_dense_slots import (
    fit,
    membership,
    networks,
    partition,
    reconstruct,
)


class SlotTests(unittest.TestCase):
    def test_masked_cells_do_not_supply_own_color(self):
        p = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
        x = torch.tensor([[3.0], [9.0], [8.0], [20.0]])
        visible = torch.tensor([True, False, False, True])
        torch.testing.assert_close(
            reconstruct(p, x, visible), torch.tensor([[3.0], [3.0], [20.0], [20.0]])
        )
        self.assertTrue(
            torch.isfinite(reconstruct(p, x, ~torch.ones_like(visible))).all()
        )

    def test_normalization_and_gradient(self):
        logits = torch.randn(60, 4, requires_grad=True)
        p = membership(logits)
        torch.testing.assert_close(p.sum(1), torch.ones(60))
        (p[:, 0].square().sum()).backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertTrue(logits.grad.abs().sum() > 0)

    def test_holdout_and_input_split(self):
        examples = [np.full((8, 6, 6, 3), i, "f") for i in range(3)]
        with patch("normal_parts.shared_dense_slots.fit") as learn:
            networks(examples, 1, 7, shared=object())
            self.assertEqual(len(learn.call_args.args[0]), 2)
            self.assertEqual([x.mean() for x in learn.call_args.args[0]], [0, 2])
        with patch(
            "normal_parts.shared_dense_slots.inputs", return_value=torch.zeros(36, 8)
        ) as record:
            fit(examples, 42, steps=1)
            self.assertTrue(all(len(c.args[0]) == 4 for c in record.call_args_list))

    def test_grouping_is_repeatable_and_covers_each_site(self):
        train = np.random.default_rng(42).random((8, 12, 10, 3), dtype="f")
        a = partition(fit([train], 42, 4, 3), train)
        b = partition(fit([train], 42, 4, 3), train)
        np.testing.assert_array_equal(a, b)
        for labels in [
            a,
            *[cluster(train, m, 7, 4) for m in ["geometry", "variation", "appearance"]],
        ]:
            seen = torch.zeros(12, 10)
            for i, j in indices(labels):
                seen[i, j] += 1
            self.assertTrue((seen == 1).all())

    def test_indexed_regions_match_grid_scores(self):
        train = np.random.default_rng(7).random((8, 12, 10, 3), dtype="f")
        labels = np.zeros((12, 10), "i")
        for k, area in enumerate(regions(12, 10, 2)):
            labels[area] = k
        old, _ = fields(train, list(train[:3]), 1, 7, side=2)
        new, _ = fields(train, list(train[:3]), 1, 7, areas=indices(labels))
        for mode in old:
            np.testing.assert_allclose(old[mode], new[mode], atol=1e-5)

    def test_validation_quality_and_permutation_invariance(self):
        labels = np.array([[0, 0], [1, 1]])
        self.assertEqual(agreement(labels, 1 - labels), 1)
        self.assertLess(agreement(labels, labels.T), 0)
        images = np.broadcast_to(labels[None, :, :, None], (3, 2, 2, 3)).astype("f")
        self.assertEqual(rmse(labels, images), 0)
        self.assertGreater(rmse(labels.T, images), 100)


class BalanceTests(unittest.TestCase):
    def test_excess_and_missing_colors_use_different_evidence(self):
        from normal_parts.shared_dense_balance import project

        delta = torch.tensor([[2.0, -3.0, 0.0]])
        ids = torch.tensor([[0, 2, 2]])
        expected = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        torch.testing.assert_close(
            project(delta, ids, expected), torch.tensor([[2.0, 3.0, 0.0]])
        )

    def test_unchanged_color_proportions_score_zero(self):
        from normal_parts.shared_dense_balance import residual

        hist = torch.tensor([[[0.25, 0.75], [0.25, 0.75]]])
        weights = torch.full((1, 2, 2), 0.5)
        torch.testing.assert_close(
            residual(hist, weights, hist), torch.zeros_like(hist)
        )

    def test_calibration_images_do_not_enter_reference(self):
        from pathlib import Path

        from normal_parts.shared_dense_prior import evaluate

        root = Path("mock")

        def paths(pattern):
            return {
                "train/good/*.png": list(range(150)),
                "validation/good/*.png": [200],
                "test/*/*.png": [],
            }[pattern]

        seen = []

        def record(train, images, nvalid, seed):
            seen.append((train.tolist(), images, nvalid))
            return {}, None

        with (
            patch.object(Path, "glob", side_effect=paths),
            patch("normal_parts.shared_dense_prior.read", side_effect=lambda p: p),
            patch("normal_parts.shared_dense_prior.grid", side_effect=lambda x: x),
        ):
            list(evaluate(root, record, extra=3))
        self.assertEqual(seen, [(list(range(96)), [200, 96, 97, 98], 4)] * 2)
