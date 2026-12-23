

from typing import Any, Mapping, Optional, Tuple, Dict
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

import torch
import torch.nn as nn
import torch.nn.functional as F



def full_feature_prediction_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred = F.layer_norm(pred.float(), (pred.size(-1),))
    target = F.layer_norm(target.detach().float(), (target.size(-1),))
    return F.mse_loss(pred, target) + (1.0 - F.cosine_similarity(pred, target, dim=-1).mean())


def safe_l2_normalize(values: torch.Tensor, dim: int = -1, eps: float = 1e-8) -> torch.Tensor:
    """L2-normalize without producing NaNs for an unused slot."""
    return values / values.norm(dim=dim, keepdim=True).clamp_min(eps)


class SlotAttentionLoss(nn.Module):
    """Self-supervised regularization for typed Slot Attention outputs.

    The two views must be in the same coordinate system.  The training
    pipeline therefore applies one shared spatial transform and uses only
    independent photometric changes between them.  If a caller introduces a
    different geometric transform, it must transform the second mask back
    before calling :meth:`mask_consistency`.

    Object-slot matching uses a detached Hungarian assignment over cosine
    similarity.  The selected slot vectors and masks themselves remain in the
    gradient path, so this is a discrete correspondence decision rather than a
    detached loss.
    """

    TERM_WEIGHTS = (
        "feature_prediction_weight",
        "object_diversity_weight",
        "object_overlap_weight",
        "object_consistency_weight",
        "object_commitment_weight",
        "mask_consistency_weight",
        "smoothness_weight",
        "dead_slot_weight",
    )

    def __init__(
        self,
        *,
        feature_prediction_weight: float = 1.0,
        object_diversity_weight: float = 0.05,
        object_overlap_weight: float = 0.05,
        object_consistency_weight: float = 0.10,
        object_commitment_weight: float = 0.10,
        mask_consistency_weight: float = 0.10,
        smoothness_weight: float = 0.01,
        dead_slot_weight: float = 0.05,
        minimum_mass: float = 0.01,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        values = {
            name: value
            for name, value in locals().items()
            if name in self.TERM_WEIGHTS
        }
        if any(not math.isfinite(value) or value < 0.0 for value in values.values()):
            raise ValueError("SlotAttentionLoss weights must be finite and non-negative.")
        if not math.isfinite(minimum_mass) or minimum_mass < 0.0:
            raise ValueError("minimum_mass must be finite and non-negative.")
        if not math.isfinite(eps) or eps <= 0.0:
            raise ValueError("eps must be finite and positive.")
        self.weights = values
        self.minimum_mass = minimum_mass
        self.eps = eps

    @staticmethod
    def _slot_mask(out: Mapping[str, Any], slot_type: int) -> torch.Tensor:
        slot_types = out["slot_types"]
        if not isinstance(slot_types, torch.Tensor) or slot_types.ndim != 1:
            raise ValueError("slot_types must be a [K] tensor shared by the batch.")
        return slot_types == slot_type

    def _select(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if values.ndim < 2 or values.shape[1] != mask.numel():
            raise ValueError("Slot tensor must have shape [B, K, ...] matching slot_types.")
        return values[:, mask.to(device=values.device)]

    def _objects(self, out: Mapping[str, Any], field: str) -> torch.Tensor:
        value = out[field]
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{field} must be a tensor.")
        return self._select(value.float(), self._slot_mask(out, 0))

    @staticmethod
    def _assignment(out: Mapping[str, Any]) -> torch.Tensor:
        assignment = out.get("assign", out.get("primary_assignments"))
        if not isinstance(assignment, torch.Tensor):
            raise KeyError("Slot output must contain assign or primary_assignments.")
        if assignment.ndim != 3:
            raise ValueError("Slot assignments must have shape [B, K, N].")
        return assignment

    def _matched_object_indices(
        self,
        out1: Mapping[str, Any],
        out2: Mapping[str, Any],
    ) -> torch.Tensor:
        obj1 = self._objects(out1, "slots")
        obj2 = self._objects(out2, "slots")
        if obj1.shape != obj2.shape:
            raise ValueError("Both views must expose the same object slot shape.")
        if obj1.size(1) == 0:
            return torch.empty(obj1.size(0), 0, dtype=torch.long, device=obj1.device)
        similarity = torch.einsum(
            "bkd,bjd->bkj",
            safe_l2_normalize(obj1, eps=self.eps),
            safe_l2_normalize(obj2, eps=self.eps),
        )
        matches: list[torch.Tensor] = []
        for batch_index in range(obj1.size(0)):
            # Matching is a discrete correspondence decision.  Gradients flow
            # through the subsequently selected vectors/masks, not the cost.
            row, column = linear_sum_assignment((-similarity[batch_index]).detach().cpu().numpy())
            if not np.array_equal(row, np.arange(obj1.size(1))):
                raise RuntimeError("Hungarian matching did not cover every object slot.")
            matches.append(torch.as_tensor(column, device=obj1.device, dtype=torch.long))
        return torch.stack(matches, dim=0)

    def _matched_objects(
        self,
        out1: Mapping[str, Any],
        out2: Mapping[str, Any],
        field: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        first = self._objects(out1, field)
        second = self._objects(out2, field)
        matches = self._matched_object_indices(out1, out2)
        if first.size(1) == 0:
            return first, second
        matched_second = torch.stack(
            [second[index, match] for index, match in enumerate(matches)], dim=0
        )
        return first, matched_second

    def object_diversity(self, out: Mapping[str, Any]) -> torch.Tensor:
        obj = self._objects(out, "slots")
        if obj.size(1) < 2:
            return obj.new_zeros(())
        z = safe_l2_normalize(obj, eps=self.eps)
        similarity = torch.einsum("bkd,bjd->bkj", z, z)
        off_diagonal = (~torch.eye(obj.size(1), device=obj.device, dtype=torch.bool)).unsqueeze(0)
        return similarity.masked_select(off_diagonal).square().mean()

    def object_overlap(self, out: Mapping[str, Any]) -> torch.Tensor:
        obj = self._objects(out, "alpha_masks").flatten(2).clamp(0.0, 1.0)
        if obj.size(1) < 2:
            return obj.new_zeros(())
        intersection = torch.einsum("bkn,bjn->bkj", obj, obj)
        mass = obj.sum(dim=-1)
        union = mass.unsqueeze(2) + mass.unsqueeze(1) - intersection
        iou = intersection / union.clamp_min(self.eps)
        off_diagonal = (~torch.eye(obj.size(1), device=obj.device, dtype=torch.bool)).unsqueeze(0)
        return iou.masked_select(off_diagonal).mean()

    def object_consistency(self, out1: Mapping[str, Any], out2: Mapping[str, Any]) -> torch.Tensor:
        first = self._select(self._assignment(out1).float(), self._slot_mask(out1, 0)).sum(dim=1)
        second = self._select(self._assignment(out2).float(), self._slot_mask(out2, 0)).sum(dim=1)
        if first.shape != second.shape:
            raise ValueError("The two views must have matching combined object assignments.")
        return F.mse_loss(first, second)

    def object_commitment(self, out1: Mapping[str, Any], out2: Mapping[str, Any]) -> torch.Tensor:
        first, second = self._matched_objects(out1, out2, "slots")
        if first.size(1) == 0:
            return first.new_zeros(())
        similarity = F.cosine_similarity(first, second, dim=-1, eps=self.eps)
        return 1.0 - similarity.mean()

    def mask_consistency(self, out1: Mapping[str, Any], out2: Mapping[str, Any]) -> torch.Tensor:
        first, second = self._matched_objects(out1, out2, "alpha_masks")
        if first.size(1) == 0:
            return first.new_zeros(())
        first = first.clamp(0.0, 1.0)
        second = second.clamp(0.0, 1.0)
        return F.mse_loss(first, second)

    def mask_smoothness(self, out: Mapping[str, Any]) -> torch.Tensor:
        masks = self._objects(out, "alpha_masks")
        if masks.shape[-2] < 2 and masks.shape[-1] < 2:
            return masks.new_zeros(())
        horizontal = (masks[..., 1:] - masks[..., :-1]).abs().mean() if masks.shape[-1] > 1 else masks.new_zeros(())
        vertical = (masks[..., 1:, :] - masks[..., :-1, :]).abs().mean() if masks.shape[-2] > 1 else masks.new_zeros(())
        return horizontal + vertical

    def dead_slot_loss(self, out: Mapping[str, Any]) -> torch.Tensor:
        """Apply only a lower occupancy floor to object-slot masks.

        This deliberately does not compare slots with one another and does
        not push their masses toward ``1 / K``. Components may therefore
        retain naturally different spatial sizes.
        """
        masks = self._objects(out, "alpha_masks")
        if masks.size(1) == 0:
            return masks.new_zeros(())
        mass = masks.mean(dim=(2, 3))
        return F.relu(self.minimum_mass - mass).square().mean()

    def components(
        self,
        out1: Mapping[str, Any],
        out2: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, torch.Tensor]:
        feature_prediction = full_feature_prediction_loss(
            out1["reconstruction"], out1["teacher_tokens"]
        )
        object_diversity = self.object_diversity(out1)
        object_overlap = self.object_overlap(out1)
        smoothness = self.mask_smoothness(out1)
        dead_slot = self.dead_slot_loss(out1)
        zero = feature_prediction.new_zeros(())
        if out2 is None:
            object_consistency = zero
            object_commitment = zero
            mask_consistency = zero
        else:
            object_consistency = self.object_consistency(out1, out2)
            object_commitment = self.object_commitment(out1, out2)
            mask_consistency = self.mask_consistency(out1, out2)
        terms = {
            "feature_prediction": feature_prediction,
            "object_diversity": object_diversity,
            "object_overlap": object_overlap,
            "object_consistency": object_consistency,
            "object_commitment": object_commitment,
            "mask_consistency": mask_consistency,
            "smoothness": smoothness,
            "dead_slot": dead_slot,
        }
        total = sum(self.weights[f"{name}_weight"] * value for name, value in terms.items())
        return {**terms, "total": total}

    def forward(
        self,
        out1: Mapping[str, Any],
        out2: Optional[Mapping[str, Any]] = None,
    ) -> torch.Tensor:
        return self.components(out1, out2)["total"]
