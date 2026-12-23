from __future__ import annotations

import unittest

import torch

from slot_attention_v3.slot_attention_v3_loss import SlotAttentionLoss


def slot_output(
    *,
    slots: torch.Tensor | None = None,
    alpha_masks: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Small valid Slot Attention output with two object slots."""
    if slots is None:
        slots = torch.tensor(
            [[
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
            ]],
            requires_grad=True,
        )
    if alpha_masks is None:
        alpha_masks = torch.tensor(
            [[
                [[1.0, 1.0], [0.0, 0.0]],
                [[0.0, 0.0], [1.0, 1.0]],
                [[0.0, 0.0], [0.0, 0.0]],
                [[0.0, 0.0], [0.0, 0.0]],
            ]],
            requires_grad=True,
        )
    assign = alpha_masks.flatten(2)
    return {
        "slots": slots,
        "alpha_masks": alpha_masks,
        "primary_assignments": assign,
        "slot_types": torch.tensor([0, 0, 1, 2]),
        "reconstruction": torch.zeros(1, 4, 3, requires_grad=True),
        "teacher_tokens": torch.ones(1, 4, 3),
    }


class SlotAttentionLossTests(unittest.TestCase):
    def setUp(self) -> None:
        self.loss = SlotAttentionLoss(
            feature_prediction_weight=1.0,
            object_diversity_weight=1.0,
            object_overlap_weight=1.0,
            object_consistency_weight=1.0,
            object_commitment_weight=1.0,
            mask_consistency_weight=1.0,
            smoothness_weight=1.0,
            dead_slot_weight=1.0,
            minimum_mass=0.10,
        )

    def test_diversity_penalizes_duplicate_object_slots(self) -> None:
        distinct = slot_output()
        duplicate = slot_output(
            slots=torch.tensor(
                [[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]]
            )
        )
        self.assertLess(self.loss.object_diversity(distinct), self.loss.object_diversity(duplicate))

    def test_overlap_and_smoothness_identify_bad_masks(self) -> None:
        clean = slot_output()
        overlapping = slot_output(
            alpha_masks=torch.ones(1, 4, 2, 2),
        )
        checkerboard = slot_output(
            alpha_masks=torch.tensor(
                [[
                    [[1.0, 0.0], [0.0, 1.0]],
                    [[0.0, 1.0], [1.0, 0.0]],
                    [[0.0, 0.0], [0.0, 0.0]],
                    [[0.0, 0.0], [0.0, 0.0]],
                ]]
            ),
        )
        self.assertLess(self.loss.object_overlap(clean), self.loss.object_overlap(overlapping))
        self.assertLess(self.loss.mask_smoothness(clean), self.loss.mask_smoothness(checkerboard))

    def test_matched_slot_and_mask_losses_are_permutation_invariant(self) -> None:
        first = slot_output()
        second = slot_output(
            slots=first["slots"].detach()[:, [1, 0, 2, 3]].clone(),
            alpha_masks=first["alpha_masks"].detach()[:, [1, 0, 2, 3]].clone(),
        )
        self.assertLess(self.loss.object_commitment(first, second), 1e-7)
        self.assertLess(self.loss.mask_consistency(first, second), 1e-7)
        self.assertLess(self.loss.object_consistency(first, second), 1e-7)

    def test_mask_consistency_is_zero_for_identical_soft_masks(self) -> None:
        soft_masks = torch.tensor(
            [[
                [[0.10, 0.25], [0.70, 0.90]],
                [[0.90, 0.75], [0.30, 0.10]],
                [[0.00, 0.00], [0.00, 0.00]],
                [[0.00, 0.00], [0.00, 0.00]],
            ]],
            requires_grad=True,
        )
        first = slot_output(alpha_masks=soft_masks)
        identical = slot_output(alpha_masks=soft_masks.detach().clone())
        shifted = slot_output(alpha_masks=torch.roll(soft_masks.detach(), shifts=1, dims=-1))

        self.assertEqual(self.loss.mask_consistency(first, identical).item(), 0.0)
        self.assertGreater(self.loss.mask_consistency(first, shifted).item(), 0.0)

    def test_dead_slot_penalty_only_targets_unused_object_slots(self) -> None:
        healthy = slot_output(
            alpha_masks=torch.tensor(
                [[
                    [[0.70, 0.70], [0.70, 0.70]],
                    [[0.20, 0.20], [0.20, 0.20]],
                    [[0.10, 0.10], [0.10, 0.10]],
                    [[0.00, 0.00], [0.00, 0.00]],
                ]]
            ),
        )
        collapsed = slot_output(
            alpha_masks=torch.tensor(
                [[
                    [[1.0, 1.0], [1.0, 1.0]],
                    [[0.0, 0.0], [0.0, 0.0]],
                    [[0.0, 0.0], [0.0, 0.0]],
                    [[0.0, 0.0], [0.0, 0.0]],
                ]]
            ).requires_grad_(),
        )
        healthy_loss = self.loss.dead_slot_loss(healthy)
        collapsed_loss = self.loss.dead_slot_loss(collapsed)

        self.assertEqual(healthy_loss.item(), 0.0)
        self.assertGreater(collapsed_loss.item(), 0.0)

        collapsed_loss.backward()
        object_gradients = collapsed["alpha_masks"].grad[:, :2]
        self.assertEqual(object_gradients[0, 0].abs().max().item(), 0.0)
        self.assertTrue(bool((object_gradients[0, 1] < 0.0).all()))

    def test_forward_returns_terms_and_backpropagates(self) -> None:
        out1 = slot_output()
        out2 = slot_output()
        terms = self.loss.components(out1, out2)
        self.assertEqual(
            set(terms),
            {
                "feature_prediction",
                "object_diversity",
                "object_overlap",
                "object_consistency",
                "object_commitment",
                "mask_consistency",
                "smoothness",
                "dead_slot",
                "total",
            },
        )
        terms["total"].backward()
        self.assertIsNotNone(out1["slots"].grad)
        self.assertIsNotNone(out1["alpha_masks"].grad)
        self.assertTrue(bool(torch.isfinite(terms["total"])))


if __name__ == "__main__":
    unittest.main()
