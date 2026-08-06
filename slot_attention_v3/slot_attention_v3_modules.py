

from typing import Optional, Tuple, Dict
import math

import torch
import torch.nn as nn
import torch.nn.functional as F




############################### # 3. Patch Feature Extractor 


class PatchFeatureExtractor(nn.Module):
    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 16,
        feature_dim: int = 384,
    ):
        super().__init__()

        grid_size = image_size // patch_size
        num_patches = grid_size * grid_size

        # Converts every 16×16 RGB patch into a 384-value vector.
        self.patch_embedding = nn.Conv2d(
            in_channels=3,
            out_channels=feature_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

        # Special token representing the whole image.
        self.class_token = nn.Parameter(
            torch.zeros(1, 1, feature_dim)
        )

        # Tells the Transformer where each patch came from.
        self.position_embedding = nn.Parameter(
            torch.zeros(1, num_patches + 1, feature_dim)
        )

        # Allows patch tokens to exchange information.
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feature_dim,
            nhead=6,
            dim_feedforward=feature_dim * 4,
            batch_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=1,
        )

    def forward(self, images):
        # images: [B, 3, 224, 224]

        x = self.patch_embedding(images)
        # [B, 384, 14, 14]

        height, width = x.shape[-2:]

        x = x.flatten(start_dim=2)
        # [B, 384, 196]

        x = x.transpose(1, 2)
        # [B, 196, 384]

        batch_size = x.shape[0]

        class_token = self.class_token.expand(
            batch_size, -1, -1
        )
        # [B, 1, 384]

        x = torch.cat([class_token, x], dim=1)
        # [B, 197, 384]

        x = x + self.position_embedding

        x = self.transformer(x)
        # [B, 197, 384]

        patch_features = x[:, 1:]
        # Remove the class token.
        # [B, 196, 384]

        return patch_features, (height, width)


class PatchFeatureExtractorV2(nn.Module):
    """Flatten an existing spatial feature map into patch tokens.

    Input:
        feature_map: [B, C, H, W]

    Output:
        patch_features: [B, H * W, C]
        grid_size: (H, W)
    """

    def forward(
        self,
        feature_map: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[int, int]]:
        if feature_map.ndim != 4:
            raise ValueError("feature_map must have shape [B, C, H, W]")

        height, width = feature_map.shape[-2:]

        # [B, C, H, W] -> [B, C, H * W] -> [B, H * W, C]
        patch_features = feature_map.flatten(start_dim=2).transpose(1, 2)

        return patch_features, (height, width)



################################ # 4. Teacher Feature Adapter

class TeacherFeatureAdapter(nn.Module):
    def __init__(
        self,
        teacher_dim: int = 384,
        adapter_dim: int = 384,
        dropout: float = 0.0,
    ):
        super().__init__()

        self.adapter = nn.Sequential(
            nn.LayerNorm(teacher_dim),
            nn.Linear(teacher_dim, adapter_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(adapter_dim, adapter_dim),
        )

        # Learned replacement vector for masked patches.
        self.mask_token = nn.Parameter(
            torch.zeros(1, 1, adapter_dim)
        )

    def forward(
        self,
        features: torch.Tensor,
        patch_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        features:   [B, N, teacher_dim]
        patch_mask: [B, N], where True means masked
        """

        adapted = self.adapter(features)
        # [B, N, adapter_dim]

        if patch_mask is not None:
            mask_token = self.mask_token.to(dtype=adapted.dtype)
            adapted = torch.where(
                patch_mask.unsqueeze(-1),
                mask_token,
                adapted,
            )

        return adapted


def generate_patch_mask(
    batch_size: int,
    num_patches: int,
    mask_ratio: float,
    device: torch.device,
) -> torch.Tensor:
    """
    Returns a Boolean mask with shape [B, N].

    True  = patch is masked
    False = patch remains visible
    """

    if batch_size < 0:
        raise ValueError("batch_size must be non-negative")
    if num_patches <= 0:
        raise ValueError("num_patches must be positive")
    if not torch.isfinite(torch.tensor(mask_ratio)):
        raise ValueError("mask_ratio must be finite")
    if not 0.0 <= mask_ratio <= 1.0:
        raise ValueError("mask_ratio must be between 0 and 1")

    if mask_ratio == 0:
        return torch.zeros(
            batch_size,
            num_patches,
            dtype=torch.bool,
            device=device,
        )

    num_masked = max(1, round(mask_ratio * num_patches))

    # Give every patch a random score.
    random_scores = torch.rand(
        batch_size,
        num_patches,
        device=device,
    )

    # Randomly order the patch indices.
    patch_indices = random_scores.argsort(dim=1)

    # Start with every patch visible.
    mask = torch.zeros(
        batch_size,
        num_patches,
        dtype=torch.bool,
        device=device,
    )

    # Mask the first num_masked random indices.
    mask.scatter_(
        dim=1,
        index=patch_indices[:, :num_masked],
        value=True,
    )

    return mask


########################################### # 5. Objectness Estimator


def estimate_objectness(
    tokens_a: torch.Tensor,
    tokens_b: Optional[torch.Tensor],
    hw: Tuple[int, int],
) -> torch.Tensor:
    """
    Args:
        tokens_a: Current image features, shape [B, N, D]
        tokens_b: Optional second-view features, shape [B, N, D]
        hw: Patch-grid size, such as (14, 14)

    Returns:
        Objectness scores, shape [B, N], between 0 and 1
    """

    batch_size, num_patches, feature_dim = tokens_a.shape
    height, width = hw

    assert num_patches == height * width

    # 1. Change the patch sequence into a spatial grid.
    # [B, N, D] -> [B, D, H, W]
    feature_map = tokens_a.transpose(1, 2)
    feature_map = feature_map.reshape(
        batch_size,
        feature_dim,
        height,
        width,
    )

    # 2. Create a smooth version using nearby patches.
    smooth = F.avg_pool2d(
        feature_map,
        kernel_size=5,
        stride=1,
        padding=2,
    )

    smooth = F.avg_pool2d(
        smooth,
        kernel_size=3,
        stride=1,
        padding=1,
    )

    # 3. Measure how different each patch is from its surroundings.
    difference = feature_map - smooth

    # Square and average the feature differences.
    # [B, D, H, W] -> [B, H, W]
    score = difference.square().mean(dim=1)

    # [B, H, W] -> [B, N]
    score = score.flatten(start_dim=1)

    # 4. Optionally compare the two image views.
    if tokens_b is not None and tokens_b.shape == tokens_a.shape:
        view_difference = (tokens_a - tokens_b).square().mean(dim=-1)

        score = score + 0.35 * view_difference

    # 5. Find low and high reference scores for each image.
    q10 = torch.quantile(
        score,
        0.10,
        dim=1,
        keepdim=True,
    )

    q90 = torch.quantile(
        score,
        0.90,
        dim=1,
        keepdim=True,
    )

    # 6. Scale the scores approximately between 0 and 1.
    objectness = (score - q10) / (q90 - q10).clamp_min(1e-6)

    # Ensure every score is between 0 and 1.
    return objectness.clamp(0.0, 1.0)



################################################ # 6. Simple Slot Initializer


class SimpleSlotInitializer(nn.Module):
    """
    Input:
        tokens: [B, N, 384]

    Output:
        slots:       [B, 16, 384]
        slot_types:  [16]
        object_idx:  [B, 13]
    """

    OBJECT = 0
    BACKGROUND = 1
    REGISTER = 2

    def __init__(
        self,
        dim: int = 384,
        num_object_slots: int = 13,
        num_background_slots: int = 2,
        num_register_slots: int = 1,
        hidden_dim: int = 416,
    ):
        super().__init__()

        self.dim = dim
        self.num_object_slots = num_object_slots
        self.num_background_slots = num_background_slots
        self.num_register_slots = num_register_slots

        # Normalizes the adapted patch tokens.
        self.input_norm = nn.LayerNorm(dim)

        # Gives every patch one learned score.
        self.patch_scorer = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

        # Converts selected patch vectors into slot vectors.
        self.object_projection = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

        # Learned starting biases.
        self.object_priors = nn.Parameter(
            torch.randn(1, num_object_slots, dim) * 0.02
        )

        self.background_priors = nn.Parameter(
            torch.randn(1, num_background_slots, dim) * 0.02
        )

        self.register_priors = nn.Parameter(
            torch.randn(1, num_register_slots, dim) * 0.02
        )

        # 0 = object, 1 = background, 2 = register
        slot_types = (
            [self.OBJECT] * num_object_slots
            + [self.BACKGROUND] * num_background_slots
            + [self.REGISTER] * num_register_slots
        )

        self.register_buffer(
            "slot_types",
            torch.tensor(slot_types, dtype=torch.long),
        )

    def forward(self, tokens: torch.Tensor):
        """
        tokens shape: [B, N, D]
        """

        if tokens.ndim != 3:
            raise ValueError(
                f"Expected [B, N, D], received {tuple(tokens.shape)}"
            )

        batch_size, num_patches, feature_dim = tokens.shape

        if feature_dim != self.dim:
            raise ValueError(
                f"Expected feature dimension {self.dim}, "
                f"received {feature_dim}"
            )

        if num_patches < self.num_object_slots:
            raise ValueError(
                "This simple version requires at least as many patches "
                "as object slots."
            )

        # ---------------------------------------------------------
        # 1. Normalize the patch tokens
        # ---------------------------------------------------------

        tokens = self.input_norm(tokens)

        # ---------------------------------------------------------
        # 2. Create the object slots
        # ---------------------------------------------------------

        # One score for every patch.
        patch_scores = self.patch_scorer(tokens).squeeze(-1)
        # Shape: [B, N]

        # Find the 13 highest-scoring patches.
        object_idx = patch_scores.topk(
            k=self.num_object_slots,
            dim=1,
        ).indices
        # Shape: [B, 13]

        # Expand the indices so torch.gather can retrieve full vectors.
        gather_idx = object_idx.unsqueeze(-1).expand(
            -1,
            -1,
            feature_dim,
        )
        # Shape: [B, 13, 384]

        selected_patches = torch.gather(
            tokens,
            dim=1,
            index=gather_idx,
        )
        # Shape: [B, 13, 384]

        object_slots = self.object_projection(selected_patches)

        object_slots = object_slots + self.object_priors.expand(
            batch_size,
            -1,
            -1,
        )
        # Shape: [B, 13, 384]

        # ---------------------------------------------------------
        # 3. Calculate one summary of the whole image
        # ---------------------------------------------------------

        global_average = tokens.mean(dim=1, keepdim=True)
        # Shape: [B, 1, 384]

        # ---------------------------------------------------------
        # 4. Create the background slots
        # ---------------------------------------------------------

        background_slots = global_average.expand(
            batch_size,
            self.num_background_slots,
            feature_dim,
        )

        background_slots = (
            background_slots
            + self.background_priors.expand(batch_size, -1, -1)
        )
        # Shape: [B, 2, 384]

        # ---------------------------------------------------------
        # 5. Create the register slot
        # ---------------------------------------------------------

        register_slots = global_average.expand(
            batch_size,
            self.num_register_slots,
            feature_dim,
        )

        register_slots = (
            register_slots
            + self.register_priors.expand(batch_size, -1, -1)
        )
        # Shape: [B, 1, 384]

        # ---------------------------------------------------------
        # 6. Join all slot types
        # ---------------------------------------------------------

        slots = torch.cat(
            [
                object_slots,
                background_slots,
                register_slots,
            ],
            dim=1,
        )
        # Shape: [B, 16, 384]

        return slots, self.slot_types, object_idx



############################################ # 8. Slot Pose Head

class SlotPoseHead(nn.Module):
    def __init__(self, slot_dim=384):
        super().__init__()

        self.net = nn.Sequential(
            nn.LayerNorm(slot_dim),
            nn.Linear(slot_dim, slot_dim),
            nn.GELU(),
            nn.Linear(slot_dim, 5),
        )

    def forward(self, slots):
        """
        slots shape: [B, K, D]

        Returns:
            poses shape: [B, K, 5]

            poses[..., 0] = centre_x
            poses[..., 1] = centre_y
            poses[..., 2] = scale_x
            poses[..., 3] = scale_y
            poses[..., 4] = angle
        """

        raw_pose = self.net(slots)  # [B, K, 5]

        centre = torch.tanh(raw_pose[..., 0:2])
        scale = 0.15 + 0.85 * torch.sigmoid(raw_pose[..., 2:4])
        angle = math.pi * torch.tanh(raw_pose[..., 4:5])

        poses = torch.cat([centre, scale, angle], dim=-1)

        return poses



######################################## # 9. Minimal Slot Router

class MinimalSlotRouter(nn.Module):
    """
    slot_types:
        0 = object slot
        1 = background slot
        2 = register slot
    """

    def __init__(
        self,
        dim: int = 384,
        balance_steps: int = 3,
        balance_mix: float = 0.5,
        register_budget: float = 0.05,
    ):
        super().__init__()

        if balance_steps < 0:
            raise ValueError("balance_steps must be non-negative")
        if not 0.0 <= balance_mix <= 1.0:
            raise ValueError("balance_mix must be between 0 and 1")
        if not 0.0 <= register_budget <= 1.0:
            raise ValueError("register_budget must be between 0 and 1")

        self.dim = dim
        self.balance_steps = balance_steps
        self.balance_mix = balance_mix
        self.register_budget = register_budget

        # Query, key and value projections.
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)

        # Learned foreground prediction for each patch.
        self.foreground_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, 1),
        )

        # Learned register gate for each patch.
        self.register_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 1),
        )

    @staticmethod
    def make_patch_coordinates(hw, device, dtype):
        """
        Creates normalized patch-centre coordinates.

        Returns:
            coordinates: [N, 2]

        Each coordinate is [x, y] in the range -1 to 1.
        """
        height, width = hw

        y = 2.0 * (
            torch.arange(height, device=device, dtype=dtype) + 0.5
        ) / height - 1.0

        x = 2.0 * (
            torch.arange(width, device=device, dtype=dtype) + 0.5
        ) / width - 1.0

        yy, xx = torch.meshgrid(y, x, indexing="ij")

        return torch.stack([xx, yy], dim=-1).reshape(-1, 2)

    def balance_object_assignments(
        self,
        assignments,
        foreground_mass,
        eps=1e-8,
    ):
        """
        Simple balancing procedure.

        assignments:
            [B, O, N]

        foreground_mass:
            [B, N]
        """
        number_of_objects = assignments.shape[1]

        if number_of_objects == 0:
            return assignments

        # Give every object slot roughly the same target mass.
        total_foreground = foreground_mass.sum(dim=-1, keepdim=True)

        demand = total_foreground / number_of_objects
        demand = demand.unsqueeze(-1)  # [B, 1, 1]

        balanced = assignments

        for _ in range(self.balance_steps):
            # Balance total mass received by each object slot.
            slot_mass = balanced.sum(dim=-1, keepdim=True)

            balanced = balanced * (
                demand / (slot_mass + eps)
            )

            # Restore the required foreground mass for every patch.
            patch_mass = balanced.sum(dim=1, keepdim=True)

            balanced = balanced * (
                foreground_mass[:, None, :]
                / (patch_mass + eps)
            )

        return balanced

    def forward(
        self,
        slots,
        patches,
        poses,
        objectness,
        slot_types,
        hw,
        use_register=True,
    ):
        """
        Args:
            slots:
                [B, K, D]

            patches:
                [B, N, D]

            poses:
                [B, K, 5]

                Pose order:
                [center_x, center_y, scale_x, scale_y, angle]

                Centres should be normalized to -1...1.
                The angle is not used here.

            objectness:
                [B, N], values from 0 to 1

            slot_types:
                [K]

            hw:
                Patch-grid shape, for example (14, 14)
        """

        if slots.ndim != 3:
            raise ValueError("slots must have shape [B, K, D]")

        batch_size, number_of_slots, dim = slots.shape

        if dim != self.dim:
            raise ValueError(
                f"Expected feature dimension {self.dim}, got {dim}."
            )

        if patches.ndim != 3:
            raise ValueError("patches must have shape [B, N, D]")

        if patches.shape[0] != batch_size or patches.shape[2] != dim:
            raise ValueError(
                "patches must match the slot batch and feature dimensions"
            )

        number_of_patches = patches.shape[1]

        if poses.shape != (batch_size, number_of_slots, 5):
            raise ValueError("poses must have shape [B, K, 5]")

        if objectness.shape != (batch_size, number_of_patches):
            raise ValueError("objectness must have shape [B, N]")

        if slot_types.ndim != 1 or slot_types.numel() != number_of_slots:
            raise ValueError("slot_types must have shape [K]")

        if not bool(torch.isin(slot_types, slot_types.new_tensor([0, 1, 2])).all()):
            raise ValueError("slot_types values must be 0, 1, or 2")

        if number_of_patches != hw[0] * hw[1]:
            raise ValueError(
                f"{number_of_patches} patches cannot form grid {hw}."
            )

        slot_types = slot_types.to(slots.device)

        object_mask = slot_types == 0
        background_mask = slot_types == 1
        register_mask = slot_types == 2

        if not object_mask.any() or not background_mask.any():
            raise ValueError(
                "slot_types must include object and background slots"
            )

        # ---------------------------------------------------------
        # 1. Query-key visual matching
        # ---------------------------------------------------------

        queries = self.to_q(slots)       # [B, K, D]
        keys = self.to_k(patches)        # [B, N, D]
        values = self.to_v(patches)      # [B, N, D]

        visual_logits = torch.einsum(
            "bkd,bnd->bkn",
            queries,
            keys,
        )

        visual_logits = visual_logits / math.sqrt(dim)

        # visual_logits: [B, K, N]

        # ---------------------------------------------------------
        # 2. Spatial pose scores
        # ---------------------------------------------------------

        patch_xy = self.make_patch_coordinates(
            hw,
            device=slots.device,
            dtype=slots.dtype,
        )

        # [B, K, 2]
        centres = poses[..., :2]

        # Ensure scales are positive and not too small.
        scales = poses[..., 2:4].abs().clamp_min(0.05)

        # [B, K, N, 2]
        difference = (
            patch_xy[None, None, :, :]
            - centres[:, :, None, :]
        )

        # Negative squared distance.
        spatial_logits = -0.5 * (
            (difference / scales[:, :, None, :]) ** 2
        ).sum(dim=-1)

        # Small type-specific spatial biases.
        type_bias = slots.new_zeros(number_of_slots)

        type_bias[background_mask] = 0.25
        type_bias[register_mask] = -1.0

        routing_logits = (
            visual_logits
            + spatial_logits
            + type_bias[None, :, None]
        )

        # routing_logits: [B, K, N]

        # ---------------------------------------------------------
        # 3. Foreground/background separation
        # ---------------------------------------------------------

        learned_fg_logits = self.foreground_head(
            patches
        ).squeeze(-1)

        # Normalize within each image.
        mean = learned_fg_logits.mean(dim=-1, keepdim=True)

        std = learned_fg_logits.std(
            dim=-1,
            keepdim=True,
            unbiased=False,
        )

        learned_foreground = torch.sigmoid(
            (learned_fg_logits - mean) / (std + 1e-6)
        )

        objectness = objectness.clamp(0.0, 1.0)

        foreground_gate = (
            0.35 * learned_foreground
            + 0.65 * objectness
        )

        foreground_mass = foreground_gate.clamp(0.02, 0.98)
        background_mass = 1.0 - foreground_mass

        # ---------------------------------------------------------
        # 4. Object assignments
        # ---------------------------------------------------------

        primary_assignments = slots.new_zeros(
            batch_size,
            number_of_slots,
            number_of_patches,
        )

        object_logits = routing_logits[:, object_mask, :]

        # Divide each patch across object slots.
        ordinary_object_assignments = F.softmax(
            object_logits,
            dim=1,
        )

        ordinary_object_assignments = (
            ordinary_object_assignments
            * foreground_mass[:, None, :]
        )

        balanced_object_assignments = (
            self.balance_object_assignments(
                ordinary_object_assignments,
                foreground_mass,
            )
        )

        object_assignments = (
            (1.0 - self.balance_mix)
            * ordinary_object_assignments
            + self.balance_mix
            * balanced_object_assignments
        )

        primary_assignments[:, object_mask, :] = (
            object_assignments
        )

        # ---------------------------------------------------------
        # 5. Background assignments
        # ---------------------------------------------------------

        background_logits = routing_logits[
            :,
            background_mask,
            :,
        ]

        background_assignments = F.softmax(
            background_logits,
            dim=1,
        )

        background_assignments = (
            background_assignments
            * background_mass[:, None, :]
        )

        primary_assignments[:, background_mask, :] = (
            background_assignments
        )

        # The primary register rows remain zero.

        # ---------------------------------------------------------
        # 6. Separate register routing
        # ---------------------------------------------------------

        register_assignments = torch.zeros_like(
            primary_assignments
        )

        if use_register and register_mask.any():
            primary_confidence = primary_assignments.max(
                dim=1
            ).values

            residual_uncertainty = 1.0 - primary_confidence

            register_gate = torch.sigmoid(
                self.register_head(patches).squeeze(-1)
            )

            register_mass = (
                self.register_budget
                * residual_uncertainty
                * register_gate
            )

            register_logits = routing_logits[
                :,
                register_mask,
                :,
            ]

            register_probabilities = F.softmax(
                register_logits,
                dim=1,
            )

            register_assignments[:, register_mask, :] = (
                register_probabilities
                * register_mass[:, None, :]
            )

        # ---------------------------------------------------------
        # 7. Gather patch information into slots
        # ---------------------------------------------------------

        assignments = (
            primary_assignments
            + register_assignments
        )

        slot_updates = torch.einsum(
            "bkn,bnd->bkd",
            assignments,
            values,
        )

        # Normalize by patch count so occupancy is comparable across
        # different grid resolutions and matches the refinement loop.
        occupancy = assignments.mean(dim=-1)

        return {
            "routing_logits": routing_logits,
            "patch_values": values,
            "primary_assignments": primary_assignments,
            "register_assignments": register_assignments,
            "assignments": assignments,
            "slot_updates": slot_updates,
            "occupancy": occupancy,
            "foreground_gate": foreground_gate,
            "foreground_mass": foreground_mass,
            "background_mass": background_mass,
        }


################################### # 10. Slot Aggregation


def aggregate_patches(
    patch_values,       # [B, N, D]
    primary_assign,     # [B, K, N]
    register_assign,    # [B, K, N]
):
    if patch_values.ndim != 3:
        raise ValueError("patch_values must have shape [B, N, D]")

    if primary_assign.ndim != 3:
        raise ValueError("primary_assign must have shape [B, K, N]")

    if register_assign.shape != primary_assign.shape:
        raise ValueError(
            "register_assign must have the same shape as primary_assign"
        )

    if (
        patch_values.shape[0] != primary_assign.shape[0]
        or patch_values.shape[1] != primary_assign.shape[2]
    ):
        raise ValueError(
            "patch_values must match assignment batch and patch dimensions"
        )

    # Combine object/background and register assignments.
    assignments = primary_assign + register_assign  # [B, K, N]

    # Weighted sum of patch information for every slot.
    updates = torch.einsum(
        "bkn,bnd->bkd",
        assignments,
        patch_values,
    )  # [B, K, D]

    # Average assignment mass received by every slot.
    occupancy = assignments.mean(dim=-1)  # [B, K]

    return updates, occupancy



###########################################  # 11. Typed Slot Transformer Block

class TypedSlotTransformerBlock(nn.Module):
    """
    Inputs:
        slots:         [B, K, D]
        patch_updates: [B, K, D]
        slot_types:    [K]
            0 = object
            1 = background
            2 = register

    Output:
        updated_slots: [B, K, D]
    """

    def __init__(self, dim=384, num_heads=8, dropout=0.0):
        super().__init__()

        if dim <= 0:
            raise ValueError("dim must be positive")
        if num_heads <= 0 or dim % num_heads != 0:
            raise ValueError("num_heads must be positive and divide dim")
        if not 0.0 <= dropout <= 1.0:
            raise ValueError("dropout must be between 0 and 1")

        self.dim = dim

        # Controls how much patch information enters each slot.
        self.update_norm = nn.LayerNorm(dim)
        self.update_gate = nn.Linear(dim, dim)

        # Object, background, and register type vectors.
        self.type_embedding = nn.Embedding(3, dim)

        # Communication between slots.
        self.attn_norm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        # Per-slot processing.
        self.mlp_norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, slots, patch_updates, slot_types):
        if slots.ndim != 3:
            raise ValueError("slots must have shape [B, K, D]")

        if slots.shape[-1] != self.dim:
            raise ValueError(
                f"Expected slot dimension {self.dim}, got {slots.shape[-1]}"
            )

        if patch_updates.shape != slots.shape:
            raise ValueError(
                "patch_updates must have the same shape as slots"
            )

        if patch_updates.device != slots.device:
            raise ValueError("patch_updates must be on the slots device")

        if patch_updates.dtype != slots.dtype:
            raise ValueError("patch_updates must have the slots dtype")

        if slot_types.ndim != 1 or slot_types.numel() != slots.shape[1]:
            raise ValueError("slot_types must have shape [K]")

        if slot_types.dtype not in (
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
        ):
            raise ValueError("slot_types must contain integer labels")

        if not bool(
            torch.isin(
                slot_types,
                slot_types.new_tensor([0, 1, 2]),
            ).all()
        ):
            raise ValueError("slot_types values must be 0, 1, or 2")

        slot_types = slot_types.to(
            device=slots.device,
            dtype=torch.long,
        )

        # 1. Decide how much new patch information to accept.
        gate = torch.sigmoid(
            self.update_gate(self.update_norm(patch_updates))
        )
        gated_updates = gate * patch_updates

        # 2. Get the type vector for each slot.
        # [K] -> [K, D] -> [1, K, D]
        type_vectors = self.type_embedding(slot_types).unsqueeze(0)

        # 3. Combine old information, new information, and slot type.
        x = slots + gated_updates + type_vectors

        # 4. Self-attention between all slots, followed by a residual.
        normalized_x = self.attn_norm(x)
        attention_output, _ = self.attention(
            normalized_x,
            normalized_x,
            normalized_x,
            need_weights=False,
        )
        x = x + attention_output

        # 5. Per-slot MLP, followed by a residual.
        x = x + self.mlp(self.mlp_norm(x))

        return x





################################################# # 12. Slot Correction

class SlotCorrection(nn.Module):
    """
    Minimal Step 12:

        merge -> retire -> reseed -> split

    Object slots must be the first `num_object_slots` slots.
    Background and register slots are left unchanged.
    """

    def __init__(
        self,
        slot_dim: int = 384,
        num_object_slots: int = 13,
        merge_iou: float = 0.56,
        merge_cosine: float = 0.70,
        merge_activity: float = 0.035,
        retire_occupancy: float = 0.015,
        retire_patience: int = 3,
        weak_occupancy: float = 0.02,
        inactive_momentum: float = 0.88,
    ) -> None:
        super().__init__()

        if slot_dim <= 0:
            raise ValueError("slot_dim must be positive")
        if num_object_slots <= 0:
            raise ValueError("num_object_slots must be positive")
        if not 0.0 <= merge_iou <= 1.0:
            raise ValueError("merge_iou must be between 0 and 1")
        if not -1.0 <= merge_cosine <= 1.0:
            raise ValueError("merge_cosine must be between -1 and 1")
        if merge_activity < 0.0:
            raise ValueError("merge_activity must be non-negative")
        if retire_occupancy < 0.0:
            raise ValueError("retire_occupancy must be non-negative")
        if retire_patience <= 0:
            raise ValueError("retire_patience must be positive")
        if weak_occupancy < 0.0:
            raise ValueError("weak_occupancy must be non-negative")
        if not 0.0 <= inactive_momentum <= 1.0:
            raise ValueError("inactive_momentum must be between 0 and 1")

        self.slot_dim = slot_dim
        self.num_object_slots = num_object_slots
        self.merge_iou = merge_iou
        self.merge_cosine = merge_cosine
        self.merge_activity = merge_activity
        self.retire_occupancy = retire_occupancy
        self.retire_patience = retire_patience
        self.weak_occupancy = weak_occupancy
        self.inactive_momentum = inactive_momentum

        # Fixed neutral representation used for inactive object slots.
        self.register_buffer(
            "object_memory",
            torch.zeros(slot_dim),
        )

        # Counts how many consecutive calls each object slot has stayed weak.
        self.register_buffer(
            "low_occupancy_streak",
            torch.zeros(num_object_slots, dtype=torch.long),
            persistent=False,
        )

    @staticmethod
    def make_grid(
        hw: Tuple[int, int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return normalized patch coordinates with shape [N, 2]."""
        h, w = hw

        ys = 2.0 * (
            torch.arange(h, device=device, dtype=dtype) + 0.5
        ) / h - 1.0
        xs = 2.0 * (
            torch.arange(w, device=device, dtype=dtype) + 0.5
        ) / w - 1.0

        yy, xx = torch.meshgrid(ys, xs, indexing="ij")

        return torch.stack([xx, yy], dim=-1).reshape(h * w, 2)

    def forward(
        self,
        slots: torch.Tensor,          # [B, K, D]
        assignments: torch.Tensor,    # [B, K, N]
        occupancy: torch.Tensor,      # [B, K]
        patch_tokens: torch.Tensor,   # [B, N, D]
        objectness: Optional[torch.Tensor],  # [B, N]
        hw: Tuple[int, int],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:

        if slots.ndim != 3:
            raise ValueError("slots must have shape [B, K, D]")

        batch_size, num_slots, slot_dim = slots.shape
        num_objects = self.num_object_slots

        if slot_dim != self.slot_dim:
            raise ValueError(
                f"Expected slot dimension {self.slot_dim}, got {slot_dim}"
            )

        if num_objects > num_slots:
            raise ValueError(
                "num_object_slots cannot exceed the total slot count"
            )

        if assignments.ndim != 3:
            raise ValueError("assignments must have shape [B, K, N]")

        if assignments.shape[:2] != (batch_size, num_slots):
            raise ValueError(
                "assignments must match the slot batch and slot dimensions"
            )

        num_patches = assignments.shape[2]

        if occupancy.shape != (batch_size, num_slots):
            raise ValueError("occupancy must have shape [B, K]")

        if patch_tokens.shape != (batch_size, num_patches, slot_dim):
            raise ValueError("patch_tokens must have shape [B, N, D]")

        if objectness is not None and objectness.shape != (
            batch_size,
            num_patches,
        ):
            raise ValueError("objectness must have shape [B, N]")

        tensors = (assignments, occupancy, patch_tokens)
        if objectness is not None:
            tensors = (*tensors, objectness)

        if any(tensor.device != slots.device for tensor in tensors):
            raise ValueError("all inputs must be on the slots device")

        if patch_tokens.dtype != slots.dtype:
            raise ValueError("patch_tokens must have the slots dtype")

        if (
            not isinstance(hw, tuple)
            or len(hw) != 2
            or hw[0] <= 0
            or hw[1] <= 0
            or hw[0] * hw[1] != num_patches
        ):
            raise ValueError("hw must be a positive grid matching N patches")

        flags = {
            name: torch.zeros(
                batch_size,
                num_slots,
                dtype=torch.bool,
                device=slots.device,
            )
            for name in (
                "retired",
                "merged",
                "persistent_weak",
                "reseeded",
                "split",
            )
        }

        # Corrections contain discrete selections and Boolean decisions.
        with torch.no_grad():
            corrected = slots.detach().clone()

            object_masks = assignments[:, :num_objects].detach()
            object_occupancy = occupancy[:, :num_objects].detach()

            normalized_slots = F.normalize(
                slots[:, :num_objects].detach(),
                dim=-1,
            )

            # ----------------------------------------------------------
            # Pairwise mask overlap and slot-vector similarity
            # ----------------------------------------------------------

            intersection = torch.einsum(
                "bin,bjn->bij",
                object_masks,
                object_masks,
            )

            mask_mass = object_masks.sum(dim=-1)

            union = (
                mask_mass[:, :, None]
                + mask_mass[:, None, :]
                - intersection
            )

            pairwise_iou = intersection / union.clamp_min(1e-6)

            pairwise_cosine = torch.einsum(
                "bid,bjd->bij",
                normalized_slots,
                normalized_slots,
            )

            diagonal = torch.eye(
                num_objects,
                dtype=torch.bool,
                device=slots.device,
            )

            pairwise_iou[:, diagonal] = -1.0
            pairwise_cosine[:, diagonal] = -1.0

            # ==========================================================
            # 1. Merge
            # ==========================================================

            for batch_index in range(batch_size):
                active_pairs = (
                    object_occupancy[batch_index, :, None]
                    >= self.merge_activity
                ) & (
                    object_occupancy[batch_index, None, :]
                    >= self.merge_activity
                )

                upper_triangle = torch.triu(
                    torch.ones_like(active_pairs),
                    diagonal=1,
                )

                candidates = (
                    upper_triangle
                    & active_pairs
                    & (
                        pairwise_iou[batch_index]
                        >= self.merge_iou
                    )
                    & (
                        pairwise_cosine[batch_index]
                        >= self.merge_cosine
                    )
                )

                if not candidates.any():
                    continue

                score = (
                    pairwise_iou[batch_index]
                    + pairwise_cosine[batch_index]
                ).masked_fill(~candidates, -1e9)

                flat_index = int(score.argmax())
                first, second = divmod(flat_index, num_objects)

                if (
                    object_occupancy[batch_index, first]
                    >= object_occupancy[batch_index, second]
                ):
                    destination, source = first, second
                else:
                    destination, source = second, first

                destination_weight = object_occupancy[
                    batch_index, destination
                ].clamp_min(1e-4)

                source_weight = object_occupancy[
                    batch_index, source
                ].clamp_min(1e-4)

                corrected[batch_index, destination] = (
                    destination_weight
                    * corrected[batch_index, destination]
                    + source_weight
                    * corrected[batch_index, source]
                ) / (destination_weight + source_weight)

                corrected[batch_index, source] = (
                    self.inactive_momentum
                    * corrected[batch_index, source]
                    + (1.0 - self.inactive_momentum)
                    * self.object_memory
                )

                flags["merged"][batch_index, destination] = True
                flags["retired"][batch_index, source] = True

            # ==========================================================
            # 2. Retire
            # ==========================================================

            mean_occupancy = object_occupancy.mean(dim=0)

            currently_weak = (
                mean_occupancy < self.retire_occupancy
            )

            self.low_occupancy_streak.copy_(
                torch.where(
                    currently_weak,
                    self.low_occupancy_streak + 1,
                    torch.zeros_like(self.low_occupancy_streak),
                )
            )

            weak_for_long_enough = (
                self.low_occupancy_streak
                >= self.retire_patience
            )

            redundant = (
                (
                    pairwise_iou
                    >= 0.75 * self.merge_iou
                )
                & (
                    pairwise_cosine
                    >= 0.85 * self.merge_cosine
                )
            ).any(dim=-1)

            for batch_index in range(batch_size):
                candidates = (
                    weak_for_long_enough
                    & redundant[batch_index]
                    & ~flags["retired"][
                        batch_index, :num_objects
                    ]
                )

                if not candidates.any():
                    continue

                # Retire the weakest valid candidate.
                candidate_occupancy = object_occupancy[
                    batch_index
                ].masked_fill(~candidates, float("inf"))

                slot_index = int(candidate_occupancy.argmin())

                corrected[batch_index, slot_index] = (
                    self.inactive_momentum
                    * corrected[batch_index, slot_index]
                    + (1.0 - self.inactive_momentum)
                    * self.object_memory
                )

                flags["persistent_weak"][
                    batch_index, slot_index
                ] = True

                flags["retired"][
                    batch_index, slot_index
                ] = True

            # ==========================================================
            # Shared unexplained-patch signal
            # ==========================================================

            object_coverage = object_masks.sum(dim=1).clamp(0.0, 1.0)
            residual = 1.0 - object_coverage

            detached_tokens = patch_tokens.detach()

            token_energy = (
                detached_tokens
                - detached_tokens.mean(dim=1, keepdim=True)
            ).square().mean(dim=-1)

            energy_q80 = torch.quantile(
                token_energy,
                0.80,
                dim=1,
                keepdim=True,
            )

            token_energy = (
                token_energy / energy_q80.clamp_min(1e-6)
            ).clamp(0.0, 1.5)

            if objectness is None:
                objectness_signal = token_energy
            else:
                objectness_signal = objectness.detach().clamp(0.0, 1.0)

            unexplained = (
                0.70 * objectness_signal
                + 0.30 * token_energy
            ) * residual

            unexplained_q90 = torch.quantile(
                unexplained,
                0.90,
                dim=1,
                keepdim=True,
            )

            unexplained = (
                unexplained
                / unexplained_q90.clamp_min(1e-6)
            ).clamp(0.0, 1.5)

            coordinates = self.make_grid(
                hw,
                patch_tokens.device,
                patch_tokens.dtype,
            )

            for batch_index in range(batch_size):
                weak_slot_order = torch.argsort(
                    object_occupancy[batch_index]
                ).tolist()

                # ======================================================
                # 3. Reseed
                # ======================================================

                receiver = next(
                    (
                        slot_index
                        for slot_index in weak_slot_order
                        if (
                            object_occupancy[
                                batch_index, slot_index
                            ] < self.weak_occupancy
                            or flags["retired"][
                                batch_index, slot_index
                            ]
                        )
                    ),
                    None,
                )

                if (
                    receiver is not None
                    and unexplained[batch_index].max() > 0.03
                ):
                    peak = int(
                        unexplained[batch_index].argmax()
                    )

                    distance_squared = (
                        coordinates - coordinates[peak]
                    ).square().sum(dim=-1)

                    region_weights = (
                        torch.exp(-distance_squared / 0.10)
                        * unexplained[batch_index]
                    )

                    region_weights = (
                        region_weights
                        / region_weights.sum().clamp_min(1e-6)
                    )

                    seed_feature = torch.einsum(
                        "n,nd->d",
                        region_weights,
                        detached_tokens[batch_index],
                    )

                    corrected[batch_index, receiver] = (
                        0.25 * corrected[batch_index, receiver]
                        + 0.75 * seed_feature
                    )

                    flags["reseeded"][
                        batch_index, receiver
                    ] = True

                # ======================================================
                # 4. Split
                # ======================================================

                object_signal = (
                    object_masks[batch_index]
                    * unexplained[batch_index].unsqueeze(0)
                )

                signal_mass = object_signal.sum(dim=-1)

                centres = torch.einsum(
                    "on,nd->od",
                    object_signal,
                    coordinates,
                )

                centres = (
                    centres
                    / signal_mass.unsqueeze(-1).clamp_min(1e-6)
                )

                displacement = (
                    coordinates.unsqueeze(0)
                    - centres.unsqueeze(1)
                )

                spread = (
                    object_signal
                    * displacement.square().sum(dim=-1)
                ).sum(dim=-1) / signal_mass.clamp_min(1e-6)

                donor_score = (
                    spread
                    * torch.sigmoid(
                        (signal_mass - 0.04) / 0.015
                    )
                    + 0.30 * signal_mass
                )

                donor = int(donor_score.argmax())

                split_receiver = next(
                    (
                        slot_index
                        for slot_index in weak_slot_order
                        if (
                            slot_index != donor
                            and not flags["reseeded"][
                                batch_index, slot_index
                            ]
                            and (
                                object_occupancy[
                                    batch_index, slot_index
                                ] < self.weak_occupancy
                                or flags["retired"][
                                    batch_index, slot_index
                                ]
                            )
                        )
                    ),
                    None,
                )

                donor_map = object_signal[donor]

                if (
                    split_receiver is None
                    or donor_score[donor] < 0.013
                    or donor_map.max() <= 0.03
                ):
                    continue

                first_peak = int(donor_map.argmax())

                first_distance = (
                    coordinates - coordinates[first_peak]
                ).square().sum(dim=-1)

                suppressed_map = donor_map * (
                    1.0
                    - 0.90
                    * torch.exp(-first_distance / 0.08)
                )

                if suppressed_map.max() <= 0.01:
                    continue

                second_peak = int(suppressed_map.argmax())

                second_distance = (
                    coordinates - coordinates[second_peak]
                ).square().sum(dim=-1)

                first_region = (
                    torch.exp(-first_distance / 0.09)
                    * unexplained[batch_index]
                )

                second_region = (
                    torch.exp(-second_distance / 0.09)
                    * unexplained[batch_index]
                )

                first_region = (
                    first_region
                    / first_region.sum().clamp_min(1e-6)
                )

                second_region = (
                    second_region
                    / second_region.sum().clamp_min(1e-6)
                )

                first_feature = torch.einsum(
                    "n,nd->d",
                    first_region,
                    detached_tokens[batch_index],
                )

                second_feature = torch.einsum(
                    "n,nd->d",
                    second_region,
                    detached_tokens[batch_index],
                )

                corrected[batch_index, donor] = (
                    0.45 * corrected[batch_index, donor]
                    + 0.55 * first_feature
                )

                corrected[batch_index, split_receiver] = (
                    0.10
                    * corrected[batch_index, split_receiver]
                    + 0.90 * second_feature
                )

                flags["split"][batch_index, donor] = True
                flags["split"][
                    batch_index, split_receiver
                ] = True

                flags["reseeded"][
                    batch_index, split_receiver
                ] = True

        # Forward pass uses corrected values.
        # Backpropagation treats the operation as the identity.
        corrected_slots = (
            slots + (corrected - slots).detach()
        )

        return corrected_slots, flags



####################################### # 13. Slot Finalization

def finalize_slots(
    slots: torch.Tensor,            # [B, K, D]
    assign: torch.Tensor,           # [B, K, N]
    register_assign: torch.Tensor,  # [B, K, N]
    poses: torch.Tensor,            # [B, K, 5]
    grid_size=(14, 14),
):
    """Package final outputs from primary and register assignments."""

    if slots.ndim != 3:
        raise ValueError("slots must have shape [B, K, D]")

    B, K, _ = slots.shape

    if assign.ndim != 3 or assign.shape[:2] != (B, K):
        raise ValueError("assign must have shape [B, K, N]")

    if register_assign.shape != assign.shape:
        raise ValueError(
            "register_assign must have the same shape as assign"
        )

    if poses.shape != (B, K, 5):
        raise ValueError("poses must have shape [B, K, 5]")

    tensors = (assign, register_assign, poses)
    if any(tensor.device != slots.device for tensor in tensors):
        raise ValueError("all inputs must be on the slots device")

    if register_assign.dtype != assign.dtype:
        raise ValueError("assignment tensors must have the same dtype")

    if (
        not isinstance(grid_size, tuple)
        or len(grid_size) != 2
        or grid_size[0] <= 0
        or grid_size[1] <= 0
    ):
        raise ValueError("grid_size must contain two positive dimensions")

    H, W = grid_size

    if H * W != assign.shape[2]:
        raise ValueError("grid_size must match the assignment patch count")

    # Convert flat patch assignments into spatial masks.
    masks = assign.reshape(B, K, H, W)

    # Masks used by the decoder.
    alpha_masks = (assign + register_assign).reshape(B, K, H, W)

    return {
        "slots": slots,                        # [B, K, D]
        "assign": assign,                      # [B, K, N]
        "register_assign": register_assign,    # [B, K, N]
        "masks": masks,                        # [B, K, H, W]
        "alpha_masks": alpha_masks,            # [B, K, H, W]
        "poses": poses,                        # [B, K, 5]
    }


############################### # 14.1 Alpha Compositional Decoder 

class AlphaCompositionalDecoder(nn.Module):
    """
    Slot types:
        0 = object
        1 = background
        2 = register
    """

    def __init__(self, slot_dim=384, hidden_dim=256):
        super().__init__()

        if slot_dim <= 0:
            raise ValueError("slot_dim must be positive")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")

        self.slot_dim = slot_dim

        input_dim = slot_dim + 2  # slot vector + relative x/y position

        def make_head():
            return nn.Sequential(
                nn.LayerNorm(input_dim),
                nn.Linear(input_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, slot_dim),
            )

        self.object_head = make_head()
        self.background_head = make_head()
        self.register_head = make_head()

    def forward(
        self,
        slots,                  # [B, S, D]
        poses,                  # [B, S, 5]
        primary_assignments,    # [B, S, N]
        register_assignments,   # [B, S, N]
        slot_types,             # [S]
        grid_size=(14, 14),
        register_budget=1.0,
    ):
        if slots.ndim != 3:
            raise ValueError("slots must have shape [B, S, D]")

        B, S, D = slots.shape

        if D != self.slot_dim:
            raise ValueError(
                f"Expected slot dimension {self.slot_dim}, got {D}"
            )

        if poses.shape != (B, S, 5):
            raise ValueError("poses must have shape [B, S, 5]")

        if primary_assignments.ndim != 3:
            raise ValueError(
                "primary_assignments must have shape [B, S, N]"
            )

        if primary_assignments.shape[:2] != (B, S):
            raise ValueError(
                "primary_assignments must match slot batch and count"
            )

        if register_assignments.shape != primary_assignments.shape:
            raise ValueError(
                "register_assignments must match primary_assignments"
            )

        if slot_types.ndim != 1 or slot_types.numel() != S:
            raise ValueError("slot_types must have shape [S]")

        if slot_types.dtype not in (
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
        ):
            raise ValueError("slot_types must contain integer labels")

        if not bool(
            torch.isin(
                slot_types,
                slot_types.new_tensor([0, 1, 2]),
            ).all()
        ):
            raise ValueError("slot_types values must be 0, 1, or 2")

        tensors = (poses, primary_assignments, register_assignments)
        if any(tensor.device != slots.device for tensor in tensors):
            raise ValueError("all decoder tensors must be on the slots device")

        if any(tensor.dtype != slots.dtype for tensor in tensors):
            raise ValueError("all decoder tensors must have the slots dtype")

        if (
            not isinstance(grid_size, tuple)
            or len(grid_size) != 2
            or grid_size[0] <= 0
            or grid_size[1] <= 0
        ):
            raise ValueError("grid_size must contain two positive dimensions")

        H, W = grid_size
        N = H * W

        if primary_assignments.shape[2] != N:
            raise ValueError("grid_size must match the assignment patch count")

        slot_types = slot_types.to(
            device=slots.device,
            dtype=torch.long,
        )

        # ---------------------------------------------------------
        # 1. Create normalized patch coordinates
        # ---------------------------------------------------------

        y = 2.0 * (
            torch.arange(H, device=slots.device, dtype=slots.dtype)
            + 0.5
        ) / H - 1.0

        x = 2.0 * (
            torch.arange(W, device=slots.device, dtype=slots.dtype)
            + 0.5
        ) / W - 1.0

        yy, xx = torch.meshgrid(y, x, indexing="ij")

        patch_coordinates = torch.stack(
            [xx, yy],
            dim=-1,
        ).reshape(1, 1, N, 2)

        # Shape: [1, 1, N, 2]

        # ---------------------------------------------------------
        # 2. Calculate coordinates relative to every slot
        # ---------------------------------------------------------

        centres = poses[..., 0:2].unsqueeze(2)  # [B, S, 1, 2]

        scales = poses[..., 2:4].abs()
        scales = scales.clamp_min(1e-6).unsqueeze(2)

        relative_coordinates = (
            patch_coordinates - centres
        ) / scales

        # Shape: [B, S, N, 2]
        # poses[..., 4] is the angle and is not used.

        # ---------------------------------------------------------
        # 3. Copy every slot across all patch positions
        # ---------------------------------------------------------

        expanded_slots = slots.unsqueeze(2).expand(
            B, S, N, D
        )

        # Shape: [B, S, N, D]

        # ---------------------------------------------------------
        # 4. Attach relative x/y coordinates
        # ---------------------------------------------------------

        decoder_input = torch.cat(
            [expanded_slots, relative_coordinates],
            dim=-1,
        )

        # Shape: [B, S, N, D + 2]

        # ---------------------------------------------------------
        # 5. Run the three decoder heads
        # ---------------------------------------------------------

        object_content = self.object_head(decoder_input)
        background_content = self.background_head(decoder_input)
        register_content = self.register_head(decoder_input)

        # Each shape: [B, S, N, D]

        all_content = torch.stack(
            [
                object_content,
                background_content,
                register_content,
            ],
            dim=2,
        )

        # Shape: [B, S, 3, N, D]

        # Select the correct head output for each slot.
        slot_type_weights = F.one_hot(
            slot_types,
            num_classes=3,
        ).to(
            device=slots.device,
            dtype=slots.dtype,
        )

        slot_type_weights = slot_type_weights.view(
            1, S, 3, 1, 1
        )

        per_slot_content = (
            all_content * slot_type_weights
        ).sum(dim=2)

        # Shape: [B, S, N, D]

        # ---------------------------------------------------------
        # 6. Create masks for each slot type
        # ---------------------------------------------------------

        object_slots = (slot_types == 0).to(
            device=slots.device,
            dtype=slots.dtype,
        )
        background_slots = (slot_types == 1).to(
            device=slots.device,
            dtype=slots.dtype,
        )
        register_slots = (slot_types == 2).to(
            device=slots.device,
            dtype=slots.dtype,
        )

        object_slots = object_slots.view(1, S, 1, 1)
        background_slots = background_slots.view(1, S, 1, 1)
        register_slots = register_slots.view(1, S, 1, 1)

        primary_weights = primary_assignments.unsqueeze(-1)
        register_weights = register_assignments.unsqueeze(-1)

        # Shapes: [B, S, N, 1]

        # ---------------------------------------------------------
        # 7. Mix object predictions
        # ---------------------------------------------------------

        object_reconstruction = (
            per_slot_content
            * primary_weights
            * object_slots
        ).sum(dim=1)

        # Shape: [B, N, D]

        # ---------------------------------------------------------
        # 8. Mix background predictions
        # ---------------------------------------------------------

        background_reconstruction = (
            per_slot_content
            * primary_weights
            * background_slots
        ).sum(dim=1)

        # Shape: [B, N, D]

        # ---------------------------------------------------------
        # 9. Mix register predictions
        # ---------------------------------------------------------

        raw_register_reconstruction = (
            per_slot_content
            * register_weights
            * register_slots
        ).sum(dim=1)

        # Shape: [B, N, D]

        budget = torch.as_tensor(
            register_budget,
            device=slots.device,
            dtype=slots.dtype,
        )

        if budget.numel() == 1:
            budget = budget.expand(B)

        if budget.numel() != B:
            raise ValueError(
                "register_budget must be scalar or contain one value per image"
            )

        if not bool(torch.isfinite(budget).all()) or bool((budget < 0).any()):
            raise ValueError("register_budget must be finite and non-negative")

        budget = budget.reshape(B, 1, 1)

        scaled_register_reconstruction = (
            raw_register_reconstruction * budget
        )

        # ---------------------------------------------------------
        # 10. Add the three reconstruction parts
        # ---------------------------------------------------------

        reconstruction = (
            object_reconstruction
            + background_reconstruction
            + scaled_register_reconstruction
        )

        # Shape: [B, N, D]

        # ---------------------------------------------------------
        # 11. Reshape assignments into alpha masks
        # ---------------------------------------------------------

        combined_assignments = (
            primary_assignments + register_assignments
        )

        alpha_masks = combined_assignments.reshape(
            B, S, H, W
        )

        return {
            "reconstruction": reconstruction,
            "per_slot_content": per_slot_content,
            "alpha_masks": alpha_masks,
            "object_reconstruction": object_reconstruction,
            "background_reconstruction": background_reconstruction,
            "raw_register_reconstruction": raw_register_reconstruction,
            "scaled_register_reconstruction": scaled_register_reconstruction,
        }


########################################### # 14.2 Diffusion-Style Decoder

class DiffusionStyleDecoder(nn.Module):
    """
    Alpha reconstruction followed by repeated feature corrections.

    This is not a conventional image diffusion model.
    It refines ViT features shaped [B, N, D].
    """

    def __init__(
        self,
        alpha_decoder,
        slot_dim=384,
        hidden_dim=256,
        max_steps=6,
    ):
        super().__init__()

        if not isinstance(alpha_decoder, nn.Module):
            raise ValueError("alpha_decoder must be a torch module")
        if slot_dim <= 0:
            raise ValueError("slot_dim must be positive")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if not isinstance(max_steps, int) or isinstance(max_steps, bool):
            raise ValueError("max_steps must be an integer")
        if max_steps < 0:
            raise ValueError("max_steps must be non-negative")

        self.alpha_decoder = alpha_decoder
        self.slot_dim = slot_dim
        self.max_steps = max_steps

        # Input:
        # latent + current reconstruction + global slot summary
        # D + D + D = 3D
        self.refinement_mlp = nn.Sequential(
            nn.LayerNorm(slot_dim * 3),
            nn.Linear(slot_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, slot_dim),
        )

    def forward(
        self,
        slots,                  # [B, S, D]
        poses,                  # [B, S, 5]
        primary_assignments,    # [B, S, N]
        register_assignments,   # [B, S, N]
        slot_types,             # [S]
        grid_size=(14, 14),
        register_budget=1.0,
        num_steps=3,
        latent=None,            # Optional [B, N, D]
    ):
        if not isinstance(num_steps, int) or isinstance(num_steps, bool):
            raise ValueError("num_steps must be an integer")
        if num_steps < 0:
            raise ValueError("num_steps must be non-negative")

        # ---------------------------------------------------------
        # 1. Produce the base alpha reconstruction
        # ---------------------------------------------------------

        alpha_output = self.alpha_decoder(
            slots=slots,
            poses=poses,
            primary_assignments=primary_assignments,
            register_assignments=register_assignments,
            slot_types=slot_types,
            grid_size=grid_size,
            register_budget=register_budget,
        )

        current = alpha_output["reconstruction"]  # [B, N, D]

        B, N, D = current.shape

        if D != self.slot_dim or slots.shape != (
            B,
            slots.shape[1],
            self.slot_dim,
        ):
            raise ValueError(
                "alpha reconstruction and slots must match slot_dim"
            )

        # ---------------------------------------------------------
        # 2. Average all slots to make one global summary
        # ---------------------------------------------------------

        slot_summary = slots.mean(dim=1)  # [B, D]

        slot_summary = slot_summary.unsqueeze(1).expand(
            B, N, D
        )

        # Shape: [B, N, D]

        # ---------------------------------------------------------
        # 3. Create a latent/noise tensor if none was supplied
        # ---------------------------------------------------------

        if latent is None:
            latent = torch.randn_like(current)
        elif latent.shape != current.shape:
            raise ValueError(
                "latent must match the alpha reconstruction shape"
            )
        elif latent.device != current.device or latent.dtype != current.dtype:
            raise ValueError(
                "latent must share the reconstruction device and dtype"
            )

        # Shape: [B, N, D]

        # ---------------------------------------------------------
        # 4. Repeatedly predict and add feature corrections
        # ---------------------------------------------------------

        num_steps = min(num_steps, self.max_steps)

        for _ in range(num_steps):
            refinement_input = torch.cat(
                [
                    latent,
                    current,
                    slot_summary,
                ],
                dim=-1,
            )

            # Shape: [B, N, 3D]
            # Default: [B, 196, 1152]

            correction = self.refinement_mlp(
                refinement_input
            )

            # Shape: [B, N, D]

            current = current + correction

        # Keep all alpha outputs, but replace the final reconstruction.
        alpha_output["base_reconstruction"] = (
            alpha_output["reconstruction"]
        )
        alpha_output["reconstruction"] = current
        alpha_output["num_refinement_steps"] = num_steps

        return alpha_output
    


############################################ # 15. Reconstructed Patch Features

class ReconstructedPatchFeatures(nn.Module):
    def forward(
        self,
        object_recon,
        background_recon=None,
        register_recon=None,
    ):
        if object_recon.ndim != 3:
            raise ValueError(
                "reconstructed features must have shape [B, N, D]"
            )

        if background_recon is None and register_recon is None:
            # Diffusion-style decoding already produced the final tensor.
            return object_recon

        if background_recon is None or register_recon is None:
            raise ValueError(
                "provide either one final reconstruction or all three parts"
            )

        components = (background_recon, register_recon)

        if any(component.shape != object_recon.shape for component in components):
            raise ValueError("all reconstruction parts must have the same shape")

        if any(component.device != object_recon.device for component in components):
            raise ValueError("all reconstruction parts must be on one device")

        if any(component.dtype != object_recon.dtype for component in components):
            raise ValueError("all reconstruction parts must have one dtype")

        # register_recon is expected to include register-budget scaling.
        feature_recon = (
            object_recon
            + background_recon
            + register_recon
        )

        # Output: [B, 196, 384]
        return feature_recon

