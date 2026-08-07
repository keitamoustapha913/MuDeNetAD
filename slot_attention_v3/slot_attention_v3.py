


from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from slot_attention_v3.slot_attention_v3_modules import (
    AlphaCompositionalDecoder,
    DiffusionStyleDecoder,
    PatchFeatureExtractor,
    PatchFeatureExtractorV2,
    TeacherFeatureAdapter,
    SimpleSlotInitializer,
    SlotPoseHead,
    MinimalSlotRouter,
    TypedSlotTransformerBlock,
    SlotCorrection,
    ReconstructedPatchFeatures,
    estimate_objectness,
    aggregate_patches,
    finalize_slots,
    generate_patch_mask,
)



@dataclass(frozen=True)
class ObjectCentricModelConfig:
    """Configuration for :class:`SlotAttentionObjectCentricModel`."""

    patch_feature_extractor: str = "v1"
    image_size: int = 224
    patch_size: int = 16
    feature_dim: int = 384
    adapter_dropout: float = 0.0
    patch_mask_ratio: float = 0.0

    num_object_slots: int = 13
    num_background_slots: int = 2
    num_register_slots: int = 1
    proposal_hidden_dim: int = 416

    num_iterations: int = 3
    num_attention_heads: int = 8
    transformer_dropout: float = 0.0

    router_balance_steps: int = 3
    router_balance_mix: float = 0.5
    router_register_budget: float = 0.05

    decoder_hidden_dim: int = 256
    decoder_mode: str = "alpha"
    diffusion_max_steps: int = 6
    diffusion_steps: int = 3

    use_slot_correction: bool = False
    freeze_patch_extractor: bool = False

    def __post_init__(self) -> None:
        if self.patch_feature_extractor not in {"v1", "v2"}:
            raise ValueError("patch_feature_extractor must be 'v1' or 'v2'")
        if self.feature_dim <= 0:
            raise ValueError("feature_dim must be positive")
        if self.patch_feature_extractor == "v1":
            if self.image_size <= 0 or self.patch_size <= 0:
                raise ValueError("image_size and patch_size must be positive")
            if self.image_size % self.patch_size != 0:
                raise ValueError("image_size must be divisible by patch_size")
            if self.feature_dim % 6 != 0:
                raise ValueError(
                    "feature_dim must be divisible by 6 for the V1 Transformer"
                )
        if self.num_attention_heads <= 0:
            raise ValueError("num_attention_heads must be positive")
        if self.feature_dim % self.num_attention_heads != 0:
            raise ValueError(
                "feature_dim must be divisible by num_attention_heads"
            )
        if self.num_object_slots <= 0:
            raise ValueError("num_object_slots must be positive")
        if self.patch_feature_extractor == "v1":
            num_patches = (self.image_size // self.patch_size) ** 2
            if self.num_object_slots > num_patches:
                raise ValueError("num_object_slots cannot exceed the patch count")
        if self.num_background_slots <= 0:
            raise ValueError("num_background_slots must be positive")
        if self.num_register_slots < 0:
            raise ValueError("num_register_slots must be non-negative")
        if self.proposal_hidden_dim <= 0:
            raise ValueError("proposal_hidden_dim must be positive")
        if self.num_iterations <= 0:
            raise ValueError("num_iterations must be positive")
        if not 0.0 <= self.adapter_dropout <= 1.0:
            raise ValueError("adapter_dropout must be between 0 and 1")
        if not 0.0 <= self.patch_mask_ratio <= 1.0:
            raise ValueError("patch_mask_ratio must be between 0 and 1")
        if not 0.0 <= self.transformer_dropout <= 1.0:
            raise ValueError("transformer_dropout must be between 0 and 1")
        if self.router_balance_steps < 0:
            raise ValueError("router_balance_steps must be non-negative")
        if not 0.0 <= self.router_balance_mix <= 1.0:
            raise ValueError("router_balance_mix must be between 0 and 1")
        if not 0.0 <= self.router_register_budget <= 1.0:
            raise ValueError("router_register_budget must be between 0 and 1")
        if self.decoder_hidden_dim <= 0:
            raise ValueError("decoder_hidden_dim must be positive")
        if self.decoder_mode not in {"alpha", "diffusion"}:
            raise ValueError("decoder_mode must be 'alpha' or 'diffusion'")
        if self.diffusion_max_steps < 0:
            raise ValueError("diffusion_max_steps must be non-negative")
        if self.diffusion_steps < 0:
            raise ValueError("diffusion_steps must be non-negative")
        if self.diffusion_steps > self.diffusion_max_steps:
            raise ValueError(
                "diffusion_steps cannot exceed diffusion_max_steps"
            )




class SlotAttentionObjectCentricModel(nn.Module):
    """End-to-end composition of the implemented Steps 3 through 15."""

    def __init__(
        self,
        config: Optional[ObjectCentricModelConfig] = None,
    ) -> None:
        super().__init__()

        self.config = config or ObjectCentricModelConfig()
        cfg = self.config

        # Step 3: patch feature tokens.
        if cfg.patch_feature_extractor == "v2":
            self.patch_extractor = PatchFeatureExtractorV2()
        elif cfg.patch_feature_extractor == "v1":
            self.patch_extractor = PatchFeatureExtractor(
                image_size=cfg.image_size,
                patch_size=cfg.patch_size,
                feature_dim=cfg.feature_dim,
            )
        else:
            raise ValueError(
                "patch_feature_extractor must be 'v1' or 'v2'"
            )

        # Step 4: teacher feature adapter.
        self.feature_adapter = TeacherFeatureAdapter(
            teacher_dim=cfg.feature_dim,
            adapter_dim=cfg.feature_dim,
            dropout=cfg.adapter_dropout,
        )

        # Step 5 is the parameter-free estimate_objectness function.

        # Step 6: typed slot initialization.
        self.slot_initializer = SimpleSlotInitializer(
            dim=cfg.feature_dim,
            num_object_slots=cfg.num_object_slots,
            num_background_slots=cfg.num_background_slots,
            num_register_slots=cfg.num_register_slots,
            hidden_dim=cfg.proposal_hidden_dim,
        )

        # Steps 8 through 12, repeated by this module as Step 7.
        self.pose_head = SlotPoseHead(slot_dim=cfg.feature_dim)
        self.slot_router = MinimalSlotRouter(
            dim=cfg.feature_dim,
            balance_steps=cfg.router_balance_steps,
            balance_mix=cfg.router_balance_mix,
            register_budget=cfg.router_register_budget,
        )
        self.slot_transformer = TypedSlotTransformerBlock(
            dim=cfg.feature_dim,
            num_heads=cfg.num_attention_heads,
            dropout=cfg.transformer_dropout,
        )
        self.slot_correction = SlotCorrection(
            slot_dim=cfg.feature_dim,
            num_object_slots=cfg.num_object_slots,
        )

        # Step 14: alpha decoding with optional iterative refinement.
        alpha_decoder = AlphaCompositionalDecoder(
            slot_dim=cfg.feature_dim,
            hidden_dim=cfg.decoder_hidden_dim,
        )
        self.feature_decoder = DiffusionStyleDecoder(
            alpha_decoder=alpha_decoder,
            slot_dim=cfg.feature_dim,
            hidden_dim=cfg.decoder_hidden_dim,
            max_steps=cfg.diffusion_max_steps,
        )

        # Step 15: final reconstructed patch features.
        self.reconstructed_features = ReconstructedPatchFeatures()

        if cfg.freeze_patch_extractor:
            self.patch_extractor.requires_grad_(False)

    @property
    def alpha_decoder(self) -> AlphaCompositionalDecoder:
        """Return the alpha decoder shared with the refinement decoder."""

        return self.feature_decoder.alpha_decoder

    @property
    def num_slots(self) -> int:
        cfg = self.config
        return (
            cfg.num_object_slots
            + cfg.num_background_slots
            + cfg.num_register_slots
        )

    def _validate_inputs(self, inputs: torch.Tensor, name: str) -> None:
        cfg = self.config

        if inputs.ndim != 4:
            if cfg.patch_feature_extractor == "v1":
                expected = "[B, 3, H, W]"
            else:
                expected = "[B, feature_dim, H, W]"
            raise ValueError(f"{name} must have shape {expected}")
        if not torch.is_floating_point(inputs):
            raise ValueError(f"{name} must contain floating-point values")

        if cfg.patch_feature_extractor == "v1":
            if inputs.shape[1] != 3:
                raise ValueError(f"{name} must contain three RGB channels")
            if inputs.shape[2:] != (cfg.image_size, cfg.image_size):
                raise ValueError(
                    f"{name} must have spatial size "
                    f"{cfg.image_size}x{cfg.image_size}"
                )
            parameter = self.patch_extractor.patch_embedding.weight
        else:
            if inputs.shape[1] != cfg.feature_dim:
                raise ValueError(
                    f"{name} must have {cfg.feature_dim} feature channels"
                )
            if inputs.shape[2] <= 0 or inputs.shape[3] <= 0:
                raise ValueError(f"{name} must have a non-empty spatial grid")
            parameter = self.feature_adapter.adapter[0].weight

        if inputs.device != parameter.device:
            raise ValueError(
                f"{name} and the model must be on the same device"
            )

    def _extract_patch_tokens(
        self,
        inputs: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[int, int]]:
        if (
            self.config.patch_feature_extractor == "v1"
            and self.config.freeze_patch_extractor
        ):
            with torch.no_grad():
                return self.patch_extractor(inputs)
        return self.patch_extractor(inputs)

    def forward(
        self,
        images: torch.Tensor,
        *,
        peer_images: Optional[torch.Tensor] = None,
        patch_mask: Optional[torch.Tensor] = None,
        use_slot_correction: Optional[bool] = None,
        decoder_mode: Optional[str] = None,
        decoder_register_budget: Any = 1.0,
        diffusion_steps: Optional[int] = None,
        diffusion_latent: Optional[torch.Tensor] = None,
        return_history: bool = False,
    ) -> Dict[str, Any]:
        """Run the combined Step 3 through Step 15 architecture.

        With V1, ``images`` and ``peer_images`` are RGB tensors shaped
        ``[B, 3, image_size, image_size]``. With V2, the same arguments carry
        feature maps shaped ``[B, feature_dim, H, W]``. ``patch_mask`` uses
        shape ``[B, H * W]`` and is applied only by Step 4. When it is omitted
        during training, ``patch_mask_ratio`` can generate one automatically.
        Main floating-point tensors must share the model device; Boolean masks
        are moved automatically.
        """

        self._validate_inputs(images, "images")

        # Step 3.
        teacher_tokens, grid_size = self._extract_patch_tokens(images)
        batch_size, num_patches, feature_dim = teacher_tokens.shape

        peer_tokens = None
        if peer_images is not None:
            self._validate_inputs(peer_images, "peer_images")
            if peer_images.shape[0] != batch_size:
                raise ValueError("peer_images must match the input batch size")
            if peer_images.dtype != images.dtype:
                raise ValueError("peer_images must have the input image dtype")
            peer_tokens, peer_grid = self._extract_patch_tokens(peer_images)
            if peer_grid != grid_size:
                raise ValueError("peer_images must produce the same patch grid")

        # Step 4.
        if (
            patch_mask is None
            and self.training
            and self.config.patch_mask_ratio > 0.0
        ):
            patch_mask = generate_patch_mask(
                batch_size=batch_size,
                num_patches=num_patches,
                mask_ratio=self.config.patch_mask_ratio,
                device=teacher_tokens.device,
            )

        if patch_mask is not None:
            if patch_mask.shape != (batch_size, num_patches):
                raise ValueError("patch_mask must have shape [B, N]")
            patch_mask = patch_mask.to(
                device=teacher_tokens.device,
                dtype=torch.bool,
            )

        adapted_tokens = self.feature_adapter(
            teacher_tokens,
            patch_mask,
        )

        # Step 5 uses unadapted teacher tokens.
        objectness = estimate_objectness(
            tokens_a=teacher_tokens,
            tokens_b=peer_tokens,
            hw=grid_size,
        )

        # Step 6.
        slots, slot_types, selected_indices = self.slot_initializer(
            adapted_tokens
        )
        initial_slots = slots

        correction_enabled = (
            self.config.use_slot_correction
            if use_slot_correction is None
            else use_slot_correction
        )

        history: Optional[List[Dict[str, Any]]]
        history = [] if return_history else None
        correction_flags = None

        # Step 7: repeat Steps 8 through 12.
        for iteration in range(self.config.num_iterations):
            # Step 8.
            poses = self.pose_head(slots)

            # Step 9.
            routing = self.slot_router(
                slots=slots,
                patches=adapted_tokens,
                poses=poses,
                objectness=objectness,
                slot_types=slot_types,
                hw=grid_size,
            )

            # Step 10 uses the router's learned value projection.
            patch_updates, occupancy = aggregate_patches(
                routing["patch_values"],
                routing["primary_assignments"],
                routing["register_assignments"],
            )

            # Step 11.
            slots = self.slot_transformer(
                slots,
                patch_updates,
                slot_types,
            )

            # Step 12.
            correction_flags = None
            if correction_enabled:
                slots, correction_flags = self.slot_correction(
                    slots=slots,
                    assignments=routing["assignments"],
                    occupancy=occupancy,
                    patch_tokens=adapted_tokens,
                    objectness=objectness,
                    hw=grid_size,
                )

            if history is not None:
                history.append(
                    {
                        "iteration": iteration,
                        "slots": slots,
                        "poses": poses,
                        "routing": routing,
                        "patch_updates": patch_updates,
                        "occupancy": occupancy,
                        "correction_flags": correction_flags,
                    }
                )

        # Step 13. Poses and assignments are from the routing pass that
        # produced the final slot update; slots include that update/correction.
        slot_outputs = finalize_slots(
            slots=slots,
            assign=routing["primary_assignments"],
            register_assign=routing["register_assignments"],
            poses=poses,
            grid_size=grid_size,
        )

        # Step 14.
        active_decoder_mode = decoder_mode or self.config.decoder_mode
        if active_decoder_mode not in {"alpha", "diffusion"}:
            raise ValueError("decoder_mode must be 'alpha' or 'diffusion'")

        decoder_arguments = {
            "slots": slot_outputs["slots"],
            "poses": slot_outputs["poses"],
            "primary_assignments": slot_outputs["assign"],
            "register_assignments": slot_outputs["register_assign"],
            "slot_types": slot_types,
            "grid_size": grid_size,
            "register_budget": decoder_register_budget,
        }

        if active_decoder_mode == "alpha":
            decoder_outputs = self.alpha_decoder(**decoder_arguments)
            reconstruction = self.reconstructed_features(
                decoder_outputs["object_reconstruction"],
                decoder_outputs["background_reconstruction"],
                decoder_outputs["scaled_register_reconstruction"],
            )
        else:
            steps = (
                self.config.diffusion_steps
                if diffusion_steps is None
                else diffusion_steps
            )
            decoder_outputs = self.feature_decoder(
                **decoder_arguments,
                num_steps=steps,
                latent=diffusion_latent,
            )
            reconstruction = self.reconstructed_features(
                decoder_outputs["reconstruction"]
            )

        # Step 15.
        height, width = grid_size
        reconstruction_map = reconstruction.reshape(
            batch_size,
            height,
            width,
            feature_dim,
        )

        return {
            "reconstruction": reconstruction,
            "reconstruction_map": reconstruction_map,
            "reconstruction_map_chw": reconstruction_map.permute(0, 3, 1, 2),
            "grid_size": grid_size,
            "teacher_tokens": teacher_tokens,
            "peer_teacher_tokens": peer_tokens,
            "adapted_tokens": adapted_tokens,
            "patch_mask": patch_mask,
            "objectness": objectness,
            "initial_slots": initial_slots,
            "selected_object_indices": selected_indices,
            "slot_types": slot_types,
            "slots": slot_outputs["slots"],
            "primary_assignments": slot_outputs["assign"],
            "register_assignments": slot_outputs["register_assign"],
            "masks": slot_outputs["masks"],
            "alpha_masks": slot_outputs["alpha_masks"],
            "poses": slot_outputs["poses"],
            "occupancy": occupancy,
            "correction_flags": correction_flags,
            "decoder_mode": active_decoder_mode,
            "decoder_outputs": decoder_outputs,
            "history": history,
        }



class SlotAttentionObjectCentricModelV2(nn.Module):
    """End-to-end composition of the implemented Steps 3 through 15."""

    def __init__(
        self,
        config: Optional[ObjectCentricModelConfig] = None,
    ) -> None:
        super().__init__()

        self.config = config or ObjectCentricModelConfig()
        cfg = self.config

        # Step 3: patch feature tokens.
        if cfg.patch_feature_extractor == "v2":
            self.patch_extractor = PatchFeatureExtractorV2()
        elif cfg.patch_feature_extractor == "v1":
            self.patch_extractor = PatchFeatureExtractor(
                image_size=cfg.image_size,
                patch_size=cfg.patch_size,
                feature_dim=cfg.feature_dim,
            )
        else:
            raise ValueError(
                "patch_feature_extractor must be 'v1' or 'v2'"
            )

        # Step 4: teacher feature adapter.
        self.feature_adapter = TeacherFeatureAdapter(
            teacher_dim=cfg.feature_dim,
            adapter_dim=cfg.feature_dim,
            dropout=cfg.adapter_dropout,
        )

        # Step 5 is the parameter-free estimate_objectness function.

        # Step 6: typed slot initialization.
        self.slot_initializer = SimpleSlotInitializer(
            dim=cfg.feature_dim,
            num_object_slots=cfg.num_object_slots,
            num_background_slots=cfg.num_background_slots,
            num_register_slots=cfg.num_register_slots,
            hidden_dim=cfg.proposal_hidden_dim,
        )

        # Steps 8 through 12, repeated by this module as Step 7.
        self.pose_head = SlotPoseHead(slot_dim=cfg.feature_dim)
        self.slot_router = MinimalSlotRouter(
            dim=cfg.feature_dim,
            balance_steps=cfg.router_balance_steps,
            balance_mix=cfg.router_balance_mix,
            register_budget=cfg.router_register_budget,
        )
        self.slot_transformer = TypedSlotTransformerBlock(
            dim=cfg.feature_dim,
            num_heads=cfg.num_attention_heads,
            dropout=cfg.transformer_dropout,
        )
        self.slot_correction = SlotCorrection(
            slot_dim=cfg.feature_dim,
            num_object_slots=cfg.num_object_slots,
        )

        # Step 14: alpha decoding with optional iterative refinement.
        alpha_decoder = AlphaCompositionalDecoder(
            slot_dim=cfg.feature_dim,
            hidden_dim=cfg.decoder_hidden_dim,
        )
        self.feature_decoder = DiffusionStyleDecoder(
            alpha_decoder=alpha_decoder,
            slot_dim=cfg.feature_dim,
            hidden_dim=cfg.decoder_hidden_dim,
            max_steps=cfg.diffusion_max_steps,
        )

        # Step 15: final reconstructed patch features.
        self.reconstructed_features = ReconstructedPatchFeatures()

        if cfg.freeze_patch_extractor:
            self.patch_extractor.requires_grad_(False)

    @property
    def alpha_decoder(self) -> AlphaCompositionalDecoder:
        """Return the alpha decoder shared with the refinement decoder."""

        return self.feature_decoder.alpha_decoder

    @property
    def num_slots(self) -> int:
        cfg = self.config
        return (
            cfg.num_object_slots
            + cfg.num_background_slots
            + cfg.num_register_slots
        )

    def _validate_inputs(self, inputs: torch.Tensor, name: str) -> None:
        cfg = self.config

        if inputs.ndim != 4:
            if cfg.patch_feature_extractor == "v1":
                expected = "[B, 3, H, W]"
            else:
                expected = "[B, feature_dim, H, W]"
            raise ValueError(f"{name} must have shape {expected}")
        if not torch.is_floating_point(inputs):
            raise ValueError(f"{name} must contain floating-point values")

        if cfg.patch_feature_extractor == "v1":
            if inputs.shape[1] != 3:
                raise ValueError(f"{name} must contain three RGB channels")
            if inputs.shape[2:] != (cfg.image_size, cfg.image_size):
                raise ValueError(
                    f"{name} must have spatial size "
                    f"{cfg.image_size}x{cfg.image_size}"
                )
            parameter = self.patch_extractor.patch_embedding.weight
        else:
            if inputs.shape[1] != cfg.feature_dim:
                raise ValueError(
                    f"{name} must have {cfg.feature_dim} feature channels"
                )
            if inputs.shape[2] <= 0 or inputs.shape[3] <= 0:
                raise ValueError(f"{name} must have a non-empty spatial grid")
            parameter = self.feature_adapter.adapter[0].weight

        if inputs.device != parameter.device:
            raise ValueError(
                f"{name} and the model must be on the same device"
            )

    def _extract_patch_tokens(
        self,
        inputs: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[int, int]]:
        if (
            self.config.patch_feature_extractor == "v1"
            and self.config.freeze_patch_extractor
        ):
            with torch.no_grad():
                return self.patch_extractor(inputs)
        return self.patch_extractor(inputs)

    def forward(
        self,
        images: torch.Tensor,
        *,
        peer_images: Optional[torch.Tensor] = None,
        patch_mask: Optional[torch.Tensor] = None,
        use_slot_correction: Optional[bool] = None,
        decoder_mode: Optional[str] = None,
        decoder_register_budget: Any = 1.0,
        diffusion_steps: Optional[int] = None,
        diffusion_latent: Optional[torch.Tensor] = None,
        return_history: bool = False,
    ) -> Dict[str, Any]:
        """Run the combined Step 3 through Step 15 architecture.

        With V1, ``images`` and ``peer_images`` are RGB tensors shaped
        ``[B, 3, image_size, image_size]``. With V2, the same arguments carry
        feature maps shaped ``[B, feature_dim, H, W]``. ``patch_mask`` uses
        shape ``[B, H * W]`` and is applied only by Step 4. When it is omitted
        during training, ``patch_mask_ratio`` can generate one automatically.
        Main floating-point tensors must share the model device; Boolean masks
        are moved automatically.
        """

        self._validate_inputs(images, "images")

        # Step 3.
        slot_teacher_tokens, grid_size = self._extract_patch_tokens(images)
        batch_size, num_patches, feature_dim = slot_teacher_tokens.shape

        peer_tokens = None
        if peer_images is not None:
            self._validate_inputs(peer_images, "peer_images")
            if peer_images.shape[0] != batch_size:
                raise ValueError("peer_images must match the input batch size")
            if peer_images.dtype != images.dtype:
                raise ValueError("peer_images must have the input image dtype")
            peer_tokens, peer_grid = self._extract_patch_tokens(peer_images)
            if peer_grid != grid_size:
                raise ValueError("peer_images must produce the same patch grid")

        # Step 4.
        if (
            patch_mask is None
            and self.training
            and self.config.patch_mask_ratio > 0.0
        ):
            patch_mask = generate_patch_mask(
                batch_size=batch_size,
                num_patches=num_patches,
                mask_ratio=self.config.patch_mask_ratio,
                device=slot_teacher_tokens.device,
            )

        if patch_mask is not None:
            if patch_mask.shape != (batch_size, num_patches):
                raise ValueError("patch_mask must have shape [B, N]")
            patch_mask = patch_mask.to(
                device=slot_teacher_tokens.device,
                dtype=torch.bool,
            )

        adapted_slot_tokens = self.feature_adapter(
            slot_teacher_tokens,
            patch_mask,
        )

        # Step 5 uses unadapted teacher tokens.
        objectness = estimate_objectness(
            tokens_a=slot_teacher_tokens,
            tokens_b=peer_tokens,
            hw=grid_size,
        )

        # Step 6.
        slots, slot_types, selected_indices = self.slot_initializer(
            adapted_slot_tokens
        )
        initial_slots = slots

        correction_enabled = (
            self.config.use_slot_correction
            if use_slot_correction is None
            else use_slot_correction
        )

        history: Optional[List[Dict[str, Any]]]
        history = [] if return_history else None
        correction_flags = None

        # Step 7: repeat Steps 8 through 12.
        for iteration in range(self.config.num_iterations):
            # Step 8.
            poses = self.pose_head(slots)

            # Step 9.
            routing = self.slot_router(
                slots=slots,
                patches=adapted_slot_tokens,
                poses=poses,
                objectness=objectness,
                slot_types=slot_types,
                hw=grid_size,
            )

            # Step 10 uses the router's learned value projection.
            patch_updates, occupancy = aggregate_patches(
                routing["patch_values"],
                routing["primary_assignments"],
                routing["register_assignments"],
            )

            # Step 11.
            slots = self.slot_transformer(
                slots,
                patch_updates,
                slot_types,
            )

            # Step 12.
            correction_flags = None
            if correction_enabled:
                slots, correction_flags = self.slot_correction(
                    slots=slots,
                    assignments=routing["assignments"],
                    occupancy=occupancy,
                    patch_tokens=adapted_slot_tokens,
                    objectness=objectness,
                    hw=grid_size,
                )

            if history is not None:
                history.append(
                    {
                        "iteration": iteration,
                        "slots": slots,
                        "poses": poses,
                        "routing": routing,
                        "patch_updates": patch_updates,
                        "occupancy": occupancy,
                        "correction_flags": correction_flags,
                    }
                )

        # Step 13. Poses and assignments are from the routing pass that
        # produced the final slot update; slots include that update/correction.
        slot_outputs = finalize_slots(
            slots=slots,
            assign=routing["primary_assignments"],
            register_assign=routing["register_assignments"],
            poses=poses,
            grid_size=grid_size,
        )

        # Step 14.
        active_decoder_mode = decoder_mode or self.config.decoder_mode
        if active_decoder_mode not in {"alpha", "diffusion"}:
            raise ValueError("decoder_mode must be 'alpha' or 'diffusion'")

        decoder_arguments = {
            "slots": slot_outputs["slots"],
            "poses": slot_outputs["poses"],
            "primary_assignments": slot_outputs["assign"],
            "register_assignments": slot_outputs["register_assign"],
            "slot_types": slot_types,
            "grid_size": grid_size,
            "register_budget": decoder_register_budget,
        }

        if active_decoder_mode == "alpha":
            decoder_outputs = self.alpha_decoder(**decoder_arguments)
            slot_teacher_reconstructed_tokens = self.reconstructed_features(
                decoder_outputs["object_reconstruction"],
                decoder_outputs["background_reconstruction"],
                decoder_outputs["scaled_register_reconstruction"],
            )
        else:
            steps = (
                self.config.diffusion_steps
                if diffusion_steps is None
                else diffusion_steps
            )
            decoder_outputs = self.feature_decoder(
                **decoder_arguments,
                num_steps=steps,
                latent=diffusion_latent,
            )
            slot_teacher_reconstructed_tokens = self.reconstructed_features(
                decoder_outputs["reconstruction"]
            )

        # Step 15.
        height, width = grid_size
        slot_teacher_reconstructed_map = slot_teacher_reconstructed_tokens.reshape(
            batch_size,
            height,
            width,
            feature_dim,
        )

        return {
            "slot_teacher_reconstructed_tokens": slot_teacher_reconstructed_tokens,
            "slot_teacher_reconstructed_map": slot_teacher_reconstructed_map,
            "slot_teacher_reconstructed_map_chw": slot_teacher_reconstructed_map.permute(0, 3, 1, 2),
            "grid_size": grid_size,
            "slot_teacher_tokens": slot_teacher_tokens,
            "peer_slot_teacher_tokens": peer_tokens,
            "adapted_slot_tokens": adapted_slot_tokens,
            "patch_mask": patch_mask,
            "objectness": objectness,
            "initial_slots": initial_slots,
            "selected_object_indices": selected_indices,
            "slot_types": slot_types,
            "slots": slot_outputs["slots"],
            "primary_assignments": slot_outputs["assign"],
            "register_assignments": slot_outputs["register_assign"],
            "masks": slot_outputs["masks"],
            "alpha_masks": slot_outputs["alpha_masks"],
            "poses": slot_outputs["poses"],
            "occupancy": occupancy,
            "correction_flags": correction_flags,
            "decoder_mode": active_decoder_mode,
            "decoder_outputs": decoder_outputs,
            "history": history,
        }



if __name__ == "__main__":
    example_config = ObjectCentricModelConfig(
        patch_feature_extractor="v1",
        image_size=32,
        patch_size=8,
        feature_dim=24,
        num_object_slots=3,
        num_background_slots=1,
        num_register_slots=1,
        proposal_hidden_dim=32,
        num_iterations=2,
        num_attention_heads=3,
        decoder_hidden_dim=32,
        diffusion_max_steps=2,
        diffusion_steps=2,
    )
    example_model = SlotAttentionObjectCentricModel(example_config)
    example_images = torch.randn(2, 3, 32, 32)
    example_output = example_model(example_images)

    print("teacher_tokens", example_output["teacher_tokens"].shape)
    print("reconstruction", example_output["reconstruction"].shape)
    print("slots", example_output["slots"].shape)
    print("masks", example_output["masks"].shape)
    print("poses", example_output["poses"].shape)
    print("\n \n")

    feature_dim_2 = 64
    image_size_2 = 40
    example_feature_map = torch.randn(
        2,
        feature_dim_2,
        image_size_2,
        image_size_2,
    )
    example_config_2 = ObjectCentricModelConfig(
        patch_feature_extractor="v2",
        feature_dim=feature_dim_2,
        num_object_slots=3,
        num_background_slots=1,
        num_register_slots=1,
        proposal_hidden_dim=32,
        num_iterations=2,
        num_attention_heads=8,
        decoder_hidden_dim=32,
        diffusion_max_steps=2,
        diffusion_steps=2,
        use_slot_correction=True,
    )
    example_model_2 = SlotAttentionObjectCentricModel(example_config_2)
    example_output_2 = example_model_2(example_feature_map)

    print("v2 teacher_tokens", example_output_2["teacher_tokens"].shape)
    print("v2 reconstruction", example_output_2["reconstruction"].shape)
    print("v2 reconstruction_map", example_output_2["reconstruction_map"].shape)
    print("v2 reconstruction_map_chw", example_output_2["reconstruction_map_chw"].shape)
    print("v2 slots", example_output_2["slots"].shape)
    print("v2 masks", example_output_2["masks"].shape)
    print("v2 poses", example_output_2["poses"].shape)




    example_config_3 = ObjectCentricModelConfig(
        patch_feature_extractor="v2",
        feature_dim=feature_dim_2,
        num_object_slots=3,
        num_background_slots=1,
        num_register_slots=1,
        proposal_hidden_dim=32,
        num_iterations=2,
        num_attention_heads=8,
        decoder_hidden_dim=32,
        diffusion_max_steps=2,
        diffusion_steps=2,
        use_slot_correction=True,
    )
    example_model_3 = SlotAttentionObjectCentricModelV2(example_config_2)
    example_output_3 = example_model_3(example_feature_map)

    print("v2 slot_teacher_tokens", example_output_3["slot_teacher_tokens"].shape) # torch.Size([2, 1600, 64])
    print("v2 slot_teacher_reconstructed_tokens", example_output_3["slot_teacher_reconstructed_tokens"].shape) # torch.Size([2, 1600, 64])
    print("v2 slot_teacher_reconstructed_map", example_output_3["slot_teacher_reconstructed_map"].shape) # torch.Size([2, 40, 40, 64])
    print("v2 slot_teacher_reconstructed_map_chw", example_output_3["slot_teacher_reconstructed_map_chw"].shape) # torch.Size([2, 64, 40, 40])
    print("v2 slots", example_output_3["slots"].shape) # torch.Size([2, 5, 64])
    print("v2 masks", example_output_3["masks"].shape) # torch.Size([2, 5, 40, 40])
    print("v2 poses", example_output_3["poses"].shape) # torch.Size([2, 5, 5])
