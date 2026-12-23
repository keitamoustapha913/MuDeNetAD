#!/usr/bin/env python3
"""
End-to-end PyTorch training for the MuDeNet logical module (A, R2).

Paper reference
---------------
Miguel Campos-Romero, Manuel Carranza-García, Robert-Jan Sips,
José C. Riquelme, "MuDeNet: A multi-patch descriptor network for
anomaly modeling", Information Fusion 132 (2026), 104214.
DOI: 10.1016/j.inffus.2026.104214

Core logical-module dependency implemented here:

    frozen teacher T  --> targets for asymmetric autoencoder A
    A                 --> stop-gradient targets for R2

    ND(P, Y) = mutually exclusive easy-location mean
               + 0.05 * global worst
               + 0.25 * top-k worst
               + 0.05 * per-image worst
    L_A  = mean_l ND(A_l(x), T_l(x))
    L_R2 = mean_l ND(R2_l(x), stopgrad(A_l(x)))
    L    = L_A + lambda_r2 * L_R2

Reproducibility boundary
------------------------
The paper specifies the asymmetric encoder/multi-decoder autoencoder,
strided-convolution encoder, transposed-convolution decoders, Z=32,
and the T -> A -> R2 supervision chain. The accessible paper does not
provide a complete layer-by-layer table for every R2 convolution.
Consequently, R2 below is a shape-faithful, multi-receptive-field CNN
replication. It is not claimed to be a bit-for-bit copy of unpublished
code.

The frozen teacher can be loaded either as:
  1. a TorchScript module returning exactly three BCHW feature maps; or
  2. a state_dict for the selected teacher architecture.

Typical MVTec LOCO usage:
    python train_mudenet_logical.py \
        --data-root /data/mvtec_loco/breakfast_box/train/good \
        --teacher-checkpoint /models/mudenet_teacher.pt \
        --teacher-arch MuDeNetReplicate \
        --teacher-format state_dict \
        --output-dir runs/breakfast_box_logical

Smoke test:
    python train_mudenet_logical.py --smoke-test --teacher-arch MuDeNetReplicate
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from tqdm import tqdm
from torchvision.models import ResNet18_Weights, resnet18

from ultralytics.nn.modules.conv import Conv
from ultralytics.nn.modules.block import PSABlock, ABlock

from slot_attention_v3.slot_attention_v3 import ObjectCentricModelConfig, SlotAttentionObjectCentricModel, SlotAttentionObjectCentricModelV2
from slot_attention_v3.slot_attention_v3_loss import SlotAttentionLoss
from slot_attention_v3.slot_attention_v3_visualisation import save_slot_visualization

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
LEGACY_OVERLAPPING_LOSS_OBJECTIVE = (
    "weighted_non_dilutable_mean_global_topk_per_image_v2"
)
LOSS_OBJECTIVE = "exclusive_non_dilutable_mean_global_topk_per_image_v3"
GLOBAL_LATENT_AUTOENCODER_ARCHITECTURE = (
    "yolov11_v76_soft_slot_initializer_v1_transpose_decoder_v9_dense_v1"
)
SPATIAL_LATENT_AUTOENCODER_ARCHITECTURE = (
    "yolov11_v32_spatial20_decoder_v6_v1"
)
AUTOENCODER_ARCHITECTURE = GLOBAL_LATENT_AUTOENCODER_ARCHITECTURE
NORMAL_MAP_MEAN_KEY = "normal_map_mean"
NORMAL_MAP_STD_KEY = "normal_map_std"
NORMAL_MAP_COUNT_KEY = "normal_map_count"
VISUALIZATION_Z_MAX_KEY = "visualization_z_max"
DEFAULT_STAGE_LOSS_WEIGHTS = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
CONTEXTUAL_R2_HEAD_ARCHITECTURE = "r2_v5_contextual_residual_3x3_v1"


@dataclass(frozen=True)
class FeatureSpec:
    channels: int
    height: int
    width: int


@dataclass
class EpochMetrics:
    loss: float
    loss_a: float
    loss_r2: float
    slot_loss: float
    slot_terms: dict[str, float]
    level_a: list[float]
    level_r2: list[float]
    batches: int
    samples: int


# -----------------------------------------------------------------------------
# Reproducibility and utility functions
# -----------------------------------------------------------------------------


def seed_everything(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        if torch.backends.cudnn.is_available():
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True


def count_parameters(module: nn.Module, trainable_only: bool = False) -> int:
    return sum(
        parameter.numel()
        for parameter in module.parameters()
        if (parameter.requires_grad or not trainable_only)
    )


def tensor_state_checksum(module: nn.Module) -> float:
    """Cheap checksum used by the smoke test to verify freezing/updates."""
    value = 0.0
    with torch.no_grad():
        for parameter in module.parameters():
            value += float(parameter.detach().double().sum().cpu())
    return value


def is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def validate_image_size(image_size: int) -> None:
    if image_size < 32 or image_size % 32 != 0:
        raise ValueError(
            "image_size must be a multiple of 32 and >= 32; "
            f"received {image_size}."
        )



def freeze_module(module: nn.Module) -> nn.Module:
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    return module


def unwrap_state_dict(checkpoint: Any) -> Mapping[str, Tensor]:
    if isinstance(checkpoint, Mapping):
        for key in (
            "lightweight_teacher",
            "teacher",
            "teacher_state_dict",
            "model_state_dict",
            "state_dict",
            "model",
        ):
            candidate = checkpoint.get(key)
            if isinstance(candidate, Mapping):
                checkpoint = candidate
                break

    if not isinstance(checkpoint, Mapping):
        raise TypeError("The teacher checkpoint does not contain a state_dict mapping.")

    tensor_items = {str(key): value for key, value in checkpoint.items() if torch.is_tensor(value)}
    if not tensor_items:
        raise ValueError("No tensors were found in the teacher state_dict.")

    cleaned: dict[str, Tensor] = {}
    prefixes = ("module.", "teacher.", "lightweight_teacher.", "model.")
    for key, value in tensor_items.items():
        new_key = key
        changed = True
        while changed:
            changed = False
            for prefix in prefixes:
                if new_key.startswith(prefix):
                    new_key = new_key[len(prefix) :]
                    changed = True
        cleaned[new_key] = value
    return cleaned


def coerce_three_feature_maps(output: Any) -> tuple[Tensor, Tensor, Tensor]:
    """Normalize common teacher output formats to an ordered 3-tensor tuple."""
    if isinstance(output, Mapping):
        preferred_key_groups = (
            ("x1", "x2", "x3"),
            ("level1", "level2", "level3"),
            ("embedding1", "embedding2", "embedding3"),
            ("feature1", "feature2", "feature3"),
        )
        values: Sequence[Any] | None = None
        for keys in preferred_key_groups:
            if all(key in output for key in keys):
                values = [output[key] for key in keys]
                break
        if values is None:
            values = [output[key] for key in sorted(output)]
    elif isinstance(output, (tuple, list)):
        values = output
    else:
        raise TypeError(
            "Teacher output must be a tuple/list/dict containing three BCHW tensors."
        )

    if len(values) != 3:
        raise ValueError(f"Expected exactly three teacher maps, received {len(values)}.")

    tensors = tuple(values)
    for index, tensor in enumerate(tensors, start=1):
        if not torch.is_tensor(tensor) or tensor.ndim != 4:
            raise ValueError(
                f"Teacher level {index} must be a BCHW tensor; got {type(tensor)!r} "
                f"with shape {getattr(tensor, 'shape', None)}."
            )
    return tensors  # type: ignore[return-value]


def feature_specs(feature_maps: Sequence[Tensor]) -> tuple[FeatureSpec, FeatureSpec, FeatureSpec]:
    if len(feature_maps) != 3:
        raise ValueError("Exactly three feature maps are required.")
    return tuple(
        FeatureSpec(int(tensor.shape[1]), int(tensor.shape[2]), int(tensor.shape[3]))
        for tensor in feature_maps
    )  # type: ignore[return-value]


def assert_aligned_feature_maps(
    prediction: Sequence[Tensor],
    target: Sequence[Tensor],
    prediction_name: str,
    target_name: str,
) -> None:
    if len(prediction) != 3 or len(target) != 3:
        raise ValueError("MuDeNet logical training requires exactly three map levels.")
    for level, (predicted, expected) in enumerate(zip(prediction, target), start=1):
        if predicted.shape != expected.shape:
            raise RuntimeError(
                f"Shape mismatch at level {level}: {prediction_name}={tuple(predicted.shape)} "
                f"versus {target_name}={tuple(expected.shape)}."
            )


# -----------------------------------------------------------------------------
# Frozen lightweight teacher replication and loading
# -----------------------------------------------------------------------------


class ResidualDilatedBlock(nn.Module):
    """Resolution-preserving residual block with a selectable receptive field."""

    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
            bias=False,
        )
        self.norm1 = nn.BatchNorm2d(channels)
        self.activation = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
            bias=False,
        )
        self.norm2 = nn.BatchNorm2d(channels)

    def forward(self, inputs: Tensor) -> Tensor:
        residual = inputs
        output = self.activation(self.norm1(self.conv1(inputs)))
        output = self.norm2(self.conv2(output))
        return self.activation(output + residual)


class FrozenResNet18Pyramid(nn.Module):
    """
    Frozen ImageNet-pretrained ResNet-18 used only to create
    pre-distillation targets.

    Expected input:
        [B, 3, 256, 256]

    Returned features:
        f1: [B,  64, 128, 128]
        f2: [B,  64,  64,  64]
        f3: [B, 128,  32,  32]
    """

    def __init__(self) -> None:
        super().__init__()

        backbone = resnet18(weights=ResNet18_Weights.DEFAULT)

        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool

        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2

        self.eval()

        for parameter in self.parameters():
            parameter.requires_grad_(False)

    @torch.inference_mode()
    def forward(self, image: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        # Initial ResNet stem, before max pooling.
        f1 = self.relu(self.bn1(self.conv1(image)))

        # First residual stage.
        x = self.maxpool(f1)
        f2 = self.layer1(x)

        # Second residual stage.
        f3 = self.layer2(f2)

        return f1, f2, f3


class UnifiedEmbeddingBuilder(nn.Module):
    """
    Creates the MuDeNet-style unified target embedding E.

    Steps:
        1. Spatially align ResNet feature maps.
        2. Concatenate along the channel dimension.
        3. Select a fixed random subset of channels.
        4. Apply channel-wise z-score normalization.
    """

    def __init__(
        self,
        output_channels: int = 128,
        random_seed: int = 42,
    ) -> None:
        super().__init__()

        # f1: 64 channels
        # f2: 64 channels
        # f3: 128 channels
        total_channels = 64 + 64 + 128

        if not 1 <= output_channels <= total_channels:
            raise ValueError(
                f"output_channels must be between 1 and {total_channels}"
            )

        generator = torch.Generator()
        generator.manual_seed(random_seed)

        selected_indices = torch.randperm(
            total_channels,
            generator=generator,
        )[:output_channels]

        # Buffers are saved in the checkpoint but are not trainable.
        self.register_buffer("channel_indices", selected_indices)

        self.register_buffer(
            "feature_mean",
            torch.zeros(1, output_channels, 1, 1),
        )

        self.register_buffer(
            "feature_std",
            torch.ones(1, output_channels, 1, 1),
        )

    def raw_embedding(
        self,
        features: Tuple[Tensor, Tensor, Tensor],
    ) -> Tensor:
        f1, f2, f3 = features
        target_size = f1.shape[-2:]

        f2_aligned = F.interpolate(
            f2,
            size=target_size,
            mode="bilinear",
            align_corners=False,
        )

        f3_aligned = F.interpolate(
            f3,
            size=target_size,
            mode="bilinear",
            align_corners=False,
        )

        concatenated = torch.cat(
            [f1, f2_aligned, f3_aligned],
            dim=1,
        )

        return concatenated[:, self.channel_indices, :, :]

    def forward(
        self,
        features: Tuple[Tensor, Tensor, Tensor],
    ) -> Tensor:
        raw = self.raw_embedding(features)

        return (raw - self.feature_mean) / self.feature_std.clamp_min(1e-6)

class FrozenResNet18MuDeNet(nn.Module):
    """
    Frozen ImageNet-pretrained ResNet-18 used only to create
    pre-distillation targets, followed by the unified embedding builder.

    Expected input:
        [B, 3, 256, 256]

    Returned features:
        E: [B, embedding_channels, 128, 128]
    """

    def __init__(
        self,
        embedding_channels: int = 128,
        random_seed: int = 42,
    ) -> None:
        super().__init__()
        self.backbone = FrozenResNet18Pyramid()
        self.embedding_builder = UnifiedEmbeddingBuilder(
            output_channels=embedding_channels,
            random_seed=random_seed,
        )

    @torch.inference_mode()
    def forward(self, image: Tensor) -> Tensor:
        features = self.backbone(image)
        return self.embedding_builder(features)

class FrozenMuDeNetTeacher(nn.Module):
    """
    Frozen teacher architecture compatible with the prior ResNet-18
    distillation replication used in this project.

    Input:  [B, 3, H, W]
    Output: three [B, embedding_channels, H/2, W/2] maps.
    """

    def __init__(self, embedding_channels: int = 128, random_seed: int = 42) -> None:
        super().__init__()
        self.backbone = FrozenResNet18Pyramid()
        self.embedding_builder = UnifiedEmbeddingBuilder(
            output_channels=embedding_channels,
            random_seed=random_seed,
        )

    @torch.inference_mode()
    def forward(self, image: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        features = self.backbone(image)
        embedding = self.embedding_builder(features)
        return embedding, embedding, embedding

class LightweightMuDeNetTeacherReplication(nn.Module):
    """
    Lightweight teacher architecture compatible with the prior ResNet-18
    distillation replication used in this project.

    Input:  [B, 3, H, W]
    Output: three [B, embedding_channels, H/2, W/2] maps.
    """

    def __init__(self, embedding_channels: int = 128, hidden_channels: int = 128) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, hidden_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
        )
        self.block1 = ResidualDilatedBlock(hidden_channels, dilation=1)
        self.block2 = ResidualDilatedBlock(hidden_channels, dilation=2)
        self.block3 = ResidualDilatedBlock(hidden_channels, dilation=4)
        self.head1 = nn.Conv2d(hidden_channels, embedding_channels, kernel_size=1)
        self.head2 = nn.Conv2d(hidden_channels, embedding_channels, kernel_size=1)
        self.head3 = nn.Conv2d(hidden_channels, embedding_channels, kernel_size=1)

    def forward(self, image: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        base = self.stem(image)
        level1 = self.block1(base)
        level2 = self.block2(level1)
        level3 = self.block3(level2)
        return self.head1(level1), self.head2(level2), self.head3(level3)



class FrozenResNet18PyramidV2(nn.Module):
    """
    Frozen ImageNet-pretrained ResNet-18 used only to create
    pre-distillation targets.

    Expected input:
        [B, 3, 640, 640]

    Returned features:
        layer1: [B,  64, 160, 160]
        layer2: [B, 128,  80,  80]
        layer3: [B, 256,  40,  40]
    """

    def __init__(self) -> None:
        super().__init__()

        backbone = resnet18(weights=ResNet18_Weights.DEFAULT)

        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool

        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3

        self.eval()

        for parameter in self.parameters():
            parameter.requires_grad_(False)

    @torch.inference_mode()
    def forward(self, image: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        # Initial ResNet stem, before max pooling.
        f1 = self.relu(self.bn1(self.conv1(image)))

        # First residual stage.
        x = self.maxpool(f1)
        layer1 = self.layer1(x)

        # Second residual stage.
        layer2 = self.layer2(layer1)

        # Third residual stage.
        layer3 = self.layer3(layer2)

        return layer1, layer2, layer3



class UnifiedEmbeddingBuilderV2(nn.Module):
    """
    Creates the MuDeNet-style unified target embedding E.

    Steps:
        1. Spatially align ResNet feature maps.
        2. Concatenate along the channel dimension.
        3. Select a fixed random subset of channels.
        4. Apply channel-wise z-score normalization.
    """

    def __init__(
        self,
        output_channels: int = 128,
        random_seed: int = 42,
        epsilon: float = 1e-6,
    ) -> None:
        super().__init__()

        # f1: 64 channels
        # f2: 128 channels
        # f3: 256 channels

        ######################################

        # Exact spatial reduction by two:
        # 160 -> 80
        # 80  -> 40
        # 40  -> 20
        self.spatial_downsample = nn.AvgPool2d(
            kernel_size=2,
            stride=2,
        )

        self.epsilon = float(epsilon)

        # -------------------------------------------------
        # Create fixed channel indices.
        #
        # These are generated only once and are saved in
        # the model state_dict as buffers.
        # -------------------------------------------------

        generator = torch.Generator(device="cpu")
        generator.manual_seed(random_seed)

        # layer2: select 64 from 128 channels.
        layer2_indices = torch.randperm(
            128,
            generator=generator,
        )[:64]

        # layer3: select 128 from 256 channels.
        layer3_indices = torch.randperm(
            256,
            generator=generator,
        )[:128]

        # Sorting does not change which channels were chosen.
        # It gives a more regular channel-access pattern.
        layer2_indices = layer2_indices.sort().values
        layer3_indices = layer3_indices.sort().values

        self.register_buffer(
            "layer2_indices",
            layer2_indices,
            persistent=True,
        )

        self.register_buffer(
            "layer3_indices",
            layer3_indices,
            persistent=True,
        )

        # -------------------------------------------------
        # Normalization statistics.
        #
        # They are initialized as identity normalization:
        # mean = 0
        # std  = 1
        #
        # They are replaced during calibration.
        # -------------------------------------------------

        self.register_buffer(
            "t1_mean",
            torch.zeros(1, 64, 1, 1),
            persistent=True,
        )
        self.register_buffer(
            "t1_std",
            torch.ones(1, 64, 1, 1),
            persistent=True,
        )

        self.register_buffer(
            "t2_mean",
            torch.zeros(1, 64, 1, 1),
            persistent=True,
        )
        self.register_buffer(
            "t2_std",
            torch.ones(1, 64, 1, 1),
            persistent=True,
        )

        self.register_buffer(
            "t3_mean",
            torch.zeros(1, 128, 1, 1),
            persistent=True,
        )
        self.register_buffer(
            "t3_std",
            torch.ones(1, 128, 1, 1),
            persistent=True,
        )

        self.register_buffer(
            "statistics_ready",
            torch.tensor(False),
            persistent=True,
        )

    def raw_embedding_descriptors(
        self,
        features: Tuple[Tensor, Tensor, Tensor],
    ) -> Tensor:
        f1, f2, f3 = features

        ########################################

        # -----------------------------------------------
        # T1
        #
        # layer1 already has 64 channels, so no selection.
        # [B,64,160,160] -> [B,64,80,80]
        # -----------------------------------------------

        t1 = self.spatial_downsample(f1)

        # -----------------------------------------------
        # T2
        #
        # Select before resizing:
        # [B,128,80,80]
        #     -> [B,64,80,80]
        #     -> [B,64,40,40]
        # -----------------------------------------------

        f2_selected = torch.index_select(
            f2,
            dim=1,
            index=self.layer2_indices,
        )

        t2 = self.spatial_downsample(f2_selected)

        # -----------------------------------------------
        # T3
        #
        # Select before resizing:
        # [B,256,40,40]
        #     -> [B,128,40,40]
        #     -> [B,128,20,20]
        # -----------------------------------------------

        f3_selected = torch.index_select(
            f3,
            dim=1,
            index=self.layer3_indices,
        )

        t3 = self.spatial_downsample(f3_selected)

        return t1, t2, t3

    def normalize_descriptors(
        self,
        descriptors: Tuple[Tensor, Tensor, Tensor],
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Apply independently calibrated channel-wise statistics.
        """

        # if not bool(self.statistics_ready.item()):
        #     raise RuntimeError(
        #         "Teacher statistics have not been calibrated. "
        #         "Run calibrate_teacher_statistics() first, or call "
        #         "forward(..., normalize=False)."
        #     )

        t1, t2, t3 = descriptors

        t1_normalized = (
            t1 - self.t1_mean
        ) / self.t1_std.clamp_min(self.epsilon)

        t2_normalized = (
            t2 - self.t2_mean
        ) / self.t2_std.clamp_min(self.epsilon)

        t3_normalized = (
            t3 - self.t3_mean
        ) / self.t3_std.clamp_min(self.epsilon)

        return (
            t1_normalized,
            t2_normalized,
            t3_normalized,
        )

    def forward(
        self,
        features: Tuple[Tensor, Tensor, Tensor],
        normalize: bool = True,
    ) -> Tensor:
        descriptors = self.raw_embedding_descriptors(features)
        if normalize:
            return self.normalize_descriptors(descriptors)
        return descriptors



class FrozenMuDeNetTeacherV2(nn.Module):
    """
    Frozen teacher architecture compatible with the prior ResNet-18
    distillation replication used in this project.

    Input:  [B, 3, H, W]
    Output: three [B, embedding_channels, H/2, W/2] maps.
    """

    def __init__(self, embedding_channels: int = 128, random_seed: int = 42) -> None:
        super().__init__()
        self.backbone = FrozenResNet18PyramidV2()
        self.embedding_builder = UnifiedEmbeddingBuilderV2(
            output_channels=embedding_channels,
            random_seed=random_seed,
        )

    @torch.inference_mode()
    def forward(self, image: Tensor, normalize: bool = True) -> tuple[Tensor, Tensor, Tensor]:
        features = self.backbone(image)
        embedding = self.embedding_builder(features, normalize=normalize)
        return embedding




def extract_images_from_batch(batch: Any) -> Tensor:
    """
    Supports common DataLoader batch formats:

        images
        (images, labels)
        [images, labels]
        {"image": images}
        {"images": images}
    """

    if isinstance(batch, Tensor):
        return batch

    if isinstance(batch, (tuple, list)):
        if len(batch) == 0:
            raise ValueError("Received an empty batch.")

        if not isinstance(batch[0], Tensor):
            raise TypeError(
                "The first item in the batch must be an image tensor."
            )

        return batch[0]

    if isinstance(batch, dict):
        if "image" in batch:
            return batch["image"]

        if "images" in batch:
            return batch["images"]

        raise KeyError(
            "Dictionary batch must contain 'image' or 'images'."
        )

    raise TypeError(
        f"Unsupported batch type: {type(batch)!r}"
    )


@torch.no_grad()
def calibrate_teacher_statistics(
    teacher: nn.Module,
    data_loader: Iterable,
    device: torch.device,
    *,
    maximum_batches: int | None = None,
) -> Tensor:
    """
    Calculate independent per-channel population mean/std for:

        T1: [B,  64, 80, 80]
        T2: [B,  64, 40, 40]
        T3: [B, 128, 20, 20]

    The calculation occurs after:
        1. ResNet extraction
        2. fixed channel selection
        3. average pooling
    """

    teacher.eval()

    wrapped_teacher = getattr(teacher, "teacher", teacher)
    statistics_owner = getattr(wrapped_teacher, "embedding_builder", None)
    required_buffers = (
        "t1_mean",
        "t1_std",
        "t2_mean",
        "t2_std",
        "t3_mean",
        "t3_std",
        "statistics_ready",
    )
    if statistics_owner is None or any(
        not hasattr(statistics_owner, name) for name in required_buffers
    ):
        raise TypeError(
            "Teacher calibration requires an embedding_builder that owns "
            "t1/t2/t3 mean and standard-deviation buffers plus "
            "statistics_ready."
        )

    stage_channels = (64, 64, 128)

    # Use float64 accumulation for numerical stability.
    channel_sums = [
        torch.zeros(
            channels,
            dtype=torch.float64,
            device=device,
        )
        for channels in stage_channels
    ]

    channel_squared_sums = [
        torch.zeros(
            channels,
            dtype=torch.float64,
            device=device,
        )
        for channels in stage_channels
    ]

    observation_counts = [0, 0, 0]

    for batch_number, batch in enumerate(data_loader):
        if (
            maximum_batches is not None
            and batch_number >= maximum_batches
        ):
            break

        images = extract_images_from_batch(batch)

        images = images.to(
            device=device,
            non_blocking=True,
        )

        # normalize=False is critical:
        # statistics must be calculated from raw descriptors.
        raw_descriptors = teacher(
            images,
            normalize=False,
        )

        for stage_index, descriptor in enumerate(raw_descriptors):
            descriptor_64 = descriptor.to(torch.float64)

            # Sum over:
            # batch, height, width
            #
            # Keep the channel dimension.
            channel_sums[stage_index] += descriptor_64.sum(
                dim=(0, 2, 3)
            )

            channel_squared_sums[
                stage_index
            ] += descriptor_64.square().sum(
                dim=(0, 2, 3)
            )

            observation_counts[stage_index] += (
                descriptor.shape[0]
                * descriptor.shape[2]
                * descriptor.shape[3]
            )

    if any(count == 0 for count in observation_counts):
        raise RuntimeError(
            "No calibration images were processed."
        )

    buffer_names = (
        ("t1_mean", "t1_std"),
        ("t2_mean", "t2_std"),
        ("t3_mean", "t3_std"),
    )

    for stage_index, (
        mean_name,
        std_name,
    ) in enumerate(buffer_names):

        count = observation_counts[stage_index]

        mean = channel_sums[stage_index] / count

        # Population variance:
        # E[x²] - E[x]²
        variance = (
            channel_squared_sums[stage_index] / count
            - mean.square()
        ).clamp_min(1e-12)

        standard_deviation = variance.sqrt()

        mean_buffer = getattr(statistics_owner, mean_name)
        std_buffer = getattr(statistics_owner, std_name)

        mean_buffer.copy_(
            mean.to(
                device=mean_buffer.device,
                dtype=mean_buffer.dtype,
            ).view(1, -1, 1, 1)
        )

        std_buffer.copy_(
            standard_deviation.to(
                device=std_buffer.device,
                dtype=std_buffer.dtype,
            ).view(1, -1, 1, 1)
        )

    statistics_owner.statistics_ready.fill_(True)
    return statistics_owner.statistics_ready


class FrozenTeacherAdapter(nn.Module):
    """Keeps the wrapped teacher frozen and normalizes its output contract."""

    def __init__(self, teacher: nn.Module) -> None:
        super().__init__()
        self.teacher = freeze_module(teacher)

    def train(self, mode: bool = True) -> "FrozenTeacherAdapter":  # noqa: ARG002
        super().train(False)
        self.teacher.eval()
        return self

    def forward(self, image: Tensor, normalize: bool = True) -> tuple[Tensor, Tensor, Tensor]:
        # Some frozen teachers use inference_mode(), whose tensors cannot be
        # saved by autograd when they are used as loss targets. Clone the
        # detached maps into ordinary tensors before returning them.
        embedding_builder = getattr(self.teacher, "embedding_builder", None)
        supports_stage_statistics = embedding_builder is not None and hasattr(
            embedding_builder,
            "statistics_ready",
        )
        if supports_stage_statistics:
            output = self.teacher(image, normalize=normalize)
        else:
            if not normalize:
                raise ValueError(
                    "Raw descriptor output is only supported by "
                    "FrozenMuDeNetTeacherV2."
                )
            output = self.teacher(image)
        return tuple(
            feature.detach().clone()
            for feature in coerce_three_feature_maps(output)
        )  # type: ignore[return-value]


def load_frozen_teacher(args: argparse.Namespace, device: torch.device) -> FrozenTeacherAdapter:
    if args.teacher_format == "torchscript":
        if args.teacher_checkpoint is None:
            raise ValueError("--teacher-checkpoint is required for --teacher-format torchscript.")
        teacher = torch.jit.load(str(args.teacher_checkpoint), map_location=device)
    elif args.teacher_format == "state_dict":
        if args.teacher_arch == "ResNet-18":
            teacher = FrozenMuDeNetTeacher(
                embedding_channels=args.teacher_channels,
            )
        elif args.teacher_arch == "MuDeNetReplicate":
            teacher = LightweightMuDeNetTeacherReplication(
                embedding_channels=args.teacher_channels,
                hidden_channels=args.teacher_width,
            )
        elif args.teacher_arch == "ResNet-18V2":
            teacher = FrozenMuDeNetTeacherV2(
                embedding_channels=args.teacher_channels,
            )
        else:
            raise ValueError(f"Unsupported teacher architecture: {args.teacher_arch}")
        if args.teacher_checkpoint is None:
            if not args.allow_missing_teacher_checkpoint:
                raise ValueError(
                    "A distilled frozen teacher checkpoint is required. Provide "
                    "--teacher-checkpoint, or use --smoke-test for synthetic wiring validation."
                )
        else:
            checkpoint = torch.load(args.teacher_checkpoint, map_location="cpu", weights_only=False)
            state_dict = unwrap_state_dict(checkpoint)
            incompatible = teacher.load_state_dict(state_dict, strict=not args.teacher_nonstrict)
            if args.teacher_nonstrict:
                if incompatible.missing_keys:
                    print(f"Warning: missing teacher keys: {incompatible.missing_keys}")
                if incompatible.unexpected_keys:
                    print(f"Warning: unexpected teacher keys: {incompatible.unexpected_keys}")
    else:
        raise ValueError(f"Unsupported teacher format: {args.teacher_format}")

    return FrozenTeacherAdapter(teacher.to(device))


# -----------------------------------------------------------------------------
# A: asymmetric encoder with three independent transpose-convolution decoders
# -----------------------------------------------------------------------------


class StridedEncoder(nn.Module):
    """Compress a square image to a [B, Z, 1, 1] latent bottleneck."""

    def __init__(
        self,
        image_size: int,
        latent_dim: int = 32,
        base_channels: int = 32,
        max_channels: int = 256,
    ) -> None:
        super().__init__()
        validate_image_size(image_size)

        layers: list[nn.Module] = []
        spatial = image_size
        in_channels = 3
        stage = 0
        while spatial > 4:
            out_channels = min(base_channels * (2**stage), max_channels)
            layers.extend(
                [
                    nn.Conv2d(
                        in_channels,
                        out_channels,
                        kernel_size=4,
                        stride=2,
                        padding=1,
                        bias=True,
                    ),
                    nn.ReLU(inplace=True),
                ]
            )
            in_channels = out_channels
            spatial //= 2
            stage += 1

        if spatial != 4:
            raise RuntimeError(f"Encoder expected a 4x4 final grid, received {spatial}x{spatial}.")

        layers.append(nn.Conv2d(in_channels, latent_dim, kernel_size=4, stride=1, padding=0))
        self.network = nn.Sequential(*layers)

    def forward(self, image: Tensor) -> Tensor:
        latent = self.network(image)
        if latent.shape[-2:] != (1, 1):
            raise RuntimeError(f"Encoder bottleneck must be 1x1, got {tuple(latent.shape)}.")
        return latent


class TransposeDecoder(nn.Module):
    """Decode [B, Z, 1, 1] into one requested teacher-map shape."""

    def __init__(
        self,
        latent_dim: int,
        output_spec: FeatureSpec,
        base_channels: int = 32,
        max_channels: int = 256,
    ) -> None:
        super().__init__()
        self.output_spec = output_spec

        target_extent = max(output_spec.height, output_spec.width)
        generated_extent = max(4, 2 ** math.ceil(math.log2(target_extent)))

        layers: list[nn.Module] = []
        current_extent = 1
        in_channels = latent_dim
        hidden_channels = max_channels

        # 1x1 -> 4x4
        is_final = generated_extent == 4
        first_out = output_spec.channels if is_final else hidden_channels
        layers.append(
            nn.ConvTranspose2d(
                in_channels,
                first_out,
                kernel_size=4,
                stride=1,
                padding=0,
                bias=True,
            )
        )
        current_extent = 4
        if not is_final:
            layers.append(nn.ReLU(inplace=True))
        in_channels = first_out

        while current_extent < generated_extent:
            next_extent = current_extent * 2
            is_final = next_extent == generated_extent
            if is_final:
                out_channels = output_spec.channels
            else:
                hidden_channels = max(base_channels, hidden_channels // 2)
                out_channels = hidden_channels

            layers.append(
                nn.ConvTranspose2d(
                    in_channels,
                    out_channels,
                    kernel_size=4,
                    stride=2,
                    padding=1,
                    bias=True,
                )
            )
            if not is_final:
                layers.append(nn.ReLU(inplace=True))
            in_channels = out_channels
            current_extent = next_extent

        self.network = nn.Sequential(*layers)

    def forward(self, latent: Tensor) -> Tensor:
        output = self.network(latent)
        target_size = (self.output_spec.height, self.output_spec.width)
        if output.shape[-2:] != target_size:
            output = F.interpolate(output, size=target_size, mode="bilinear", align_corners=False)
        return output



class YOLOv11BackboneVariantV25(nn.Module):
    def __init__(self, in_channels=3, latent_dim=32):
        super().__init__()
        self.model = nn.Sequential(
            Conv(in_channels, 8, 3, 2),
            Conv(8, 16, 3, 2),
            Conv(16, 32, 3, 2),
            Conv(32, 64, 3, 2),
            Conv(64, 64, 3, 2),
            PSABlock(64, 0.5, 4, True),
            Conv(64, 32, k=3, s=2),
            Conv(32, latent_dim, k=3, s=2),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

    def forward(self, x):
        return self.model(x)

class YOLOv11BackboneVariantV31(nn.Module):
    def __init__(self, in_channels=3, latent_dim=32):
        super().__init__()

        self.model = nn.Sequential(
            Conv(in_channels, 8, 3, 2),
            Conv(8, 16, 3, 2),
            Conv(16, 32, 3, 2),
            Conv(32, 64, 3, 2),
            Conv(64, latent_dim, 3, 2),
            PSABlock(latent_dim, 0.5, 4, True),
            nn.AdaptiveAvgPool2d((1, 1))
        )

    def forward(self, x):
        return self.model(x)



class YOLOv11BackboneVariantV55(nn.Module):
    def __init__(self, in_channels=3, latent_dim=256):
        super().__init__()

        self.model = nn.Sequential(
            Conv(in_channels, 8, 3, 2),
            Conv(8, 16, 3, 2),
            Conv(16, 32, 3, 2),
            Conv(32, 64, 3, 2),
            Conv(64, 32, 3, 2),
            PSABlock(32, 0.5, 4, True),
            Conv(32, 64, k=3, s=2),
            Conv(64, 128, k=3, s=2),
            nn.Conv2d(
                128,
                latent_dim,
                kernel_size=5,
                stride=1,
                padding=0,
            ),
        )

    def forward(self, x):
        return self.model(x)


class YOLOv11BackboneVariantV58(nn.Module):
    def __init__(self, in_channels=3, latent_dim=256):
        super().__init__()

        self.model = nn.Sequential(
            Conv(in_channels, 8, 3, 2),
            Conv(8, 16, 3, 2),
            Conv(16, 32, 3, 2),
            Conv(32, 64, 3, 2),
            Conv(64, 32, 3, 2),
            PSABlock(32, 0.5, 4, True),
            Conv(32, 64, k=3, s=2),
            Conv(64, 128, k=3, s=2),
            nn.AdaptiveAvgPool2d((1, 1)),
            Conv(128, latent_dim, 1, 2),
        )

    def forward(self, x):
        return self.model(x)


class YOLOv11BackboneVariantV59(nn.Module):
    def __init__(self, in_channels=3, latent_dim=256):
        super().__init__()

        self.model = nn.Sequential(
            Conv(in_channels, 8, 3, 2),
            Conv(8, 16, 3, 2),
            Conv(16, 32, 3, 2),
            Conv(32, 64, 3, 2),
            Conv(64, 32, 3, 2),
            PSABlock(32, 0.5, 4, True),
            nn.Flatten(1),
            nn.Linear(32 * 20 * 20, latent_dim),
            nn.Unflatten(1, (latent_dim, 1, 1))
        )

    def forward(self, x):
        return self.model(x)

class YOLOv11BackboneVariantV60(nn.Module):
    def __init__(self, in_channels=3, latent_dim=256):
        super().__init__()

        self.model = nn.Sequential(
            Conv(in_channels, 8, 3, 2),
            Conv(8, 16, 3, 2),
            Conv(16, 32, 3, 2),
            Conv(32, 64, 3, 2),
            Conv(64, 32, 3, 2),
            PSABlock(32, 0.5, 4, True),
            Conv(32, 64, k=3, s=2),
            Conv(64, 128, k=3, s=2),
            nn.Flatten(1),
            nn.Linear(128 * 5 * 5 , latent_dim),
            nn.ReLU(inplace=True),
            nn.Unflatten(1, (latent_dim, 1, 1))
        )

    def forward(self, x):
        return self.model(x)


class YOLOv11BackboneVariantV68(nn.Module):
    def __init__(self, in_channels=3, latent_dim=1024):
        super().__init__()

        self.model = nn.Sequential(
            Conv(in_channels, 8, 3, 2),
            Conv(8, 16, 3, 2),
            Conv(16, 32, 3, 2),
            Conv(32, 64, 3, 4),
            Conv(64, 64, 3, 4),

            PSABlock(64, 1.0, 8, True),

            Conv(64, 128, 3, 2),

            nn.Conv2d(
                in_channels=128,
                out_channels=256,
                kernel_size=3,
                stride=2,
                padding=0,
                bias=True,
            ),

            nn.Conv2d(
                in_channels=256,
                out_channels=latent_dim,
                kernel_size=1,
                stride=2,
                padding=0,
                bias=True,
            ),
        )

    def forward(self, x):
        return self.model(x)


class YOLOv11BackboneVariantV70(nn.Module):
    def __init__(self, in_channels=3, latent_dim = 1024):
        super().__init__()

        self.model = nn.Sequential(
            Conv(in_channels, 8, 3, 2),
            Conv(8, 16, 3, 2),
            Conv(16, 32, 3, 2),
            Conv(32, 64, 3, 2),
            Conv(64, 64, 3, 2),

            ABlock(64, 8, 1.2, 4),

            Conv(64, 64, 3, 2),

            PSABlock(64, 1.0, 8, True),

            Conv(64, 64, 3, 2),

            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=2,
                stride=2,
                padding=0,
                bias=True,
            ),

            nn.Conv2d(
                in_channels=128,
                out_channels=latent_dim,
                kernel_size=1,
                stride=2,
                padding=0,
                bias=True,
            ),
        )

    def forward(self, x):
        return self.model(x)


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
            adapted = torch.where(
                patch_mask.unsqueeze(-1),
                self.mask_token,
                adapted,
            )

        return adapted


class YOLOv11BackboneVariantV72(nn.Module):
    def __init__(self, in_channels=3, latent_dim = 1024):
        super().__init__()

        self.model_backbone = nn.Sequential(
            Conv(in_channels, 8, 3, 2),
            Conv(8, 16, 3, 2),
            Conv(16, 32, 3, 2),
            Conv(32, 64, 3, 2),
            Conv(64, 64, 3, 2),


        )

        self.feature_extractor = PatchFeatureExtractorV2()

        self.teacher_adapter = TeacherFeatureAdapter(64, 64, 0.0)


        self.model = nn.Sequential(
            nn.Identity(),


            ABlock(64, 8, 1.2, 4),

            Conv(64, 64, 3, 2),

            PSABlock(64, 1.0, 8, True),

            Conv(64, 64, 3, 2),

            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=2,
                stride=2,
                padding=0,
                bias=True,
            ),

            nn.Conv2d(
                in_channels=128,
                out_channels=latent_dim,
                kernel_size=2,
                stride=2,
                padding=0,
                bias=True,
            ),
        )



    def forward(self, x):

        # x: [B, C, H, W]
        # B = x.shape[0]

        x = self.model_backbone(x)

        B , C , H, W = x.shape
        teacher_tokens, grid_size = self.feature_extractor(x)
        # [B, N, C] teacher_tokens

        num_patches = teacher_tokens.shape[1]

        if self.training:
            patch_mask = generate_patch_mask(
                    batch_size=B,
                    num_patches=num_patches,
                    mask_ratio=0.1,
                    device=x.device
                )

            patch_mask = patch_mask.to(
                    device=x.device,
                    dtype=torch.bool,
                )

        else :
            patch_mask = torch.zeros(
                B,
                num_patches,
                dtype=torch.bool,
                device=x.device,
            )

        adapted_tokens = self.teacher_adapter(
            teacher_tokens,
            patch_mask,
        )

        # height, width = grid_size
        reconstruction_map = adapted_tokens.reshape(
            B,
            H,
            W,
            C,
        )


        return self.model(reconstruction_map.permute(0, 3, 1, 2))



class YOLOv11BackboneVariantV73(nn.Module):
    def __init__(self, in_channels=3, latent_dim=1024):
        super().__init__()

        self.model_backbone = nn.Sequential(
            Conv(in_channels, 8, 3, 2),
            Conv(8, 16, 3, 2),
            Conv(16, 32, 3, 2),
            Conv(32, 64, 3, 2),
            Conv(64, 64, 3, 2),
        )

        slot_config = ObjectCentricModelConfig(
            patch_feature_extractor="v2",
            patch_mask_ratio=0.1,
            feature_dim=64,
            num_object_slots=16,
            num_background_slots=2,
            num_register_slots=1,
            num_iterations=3,
            num_attention_heads=8,
            decoder_hidden_dim=32,
            diffusion_max_steps=2,
            diffusion_steps=2,
            use_slot_correction=True,
        )

        self.slot_model = SlotAttentionObjectCentricModel(slot_config)

        self.model = nn.Sequential(
            nn.Identity(),
            ABlock(64, 8, 1.2, 4),
            Conv(64, 64, 3, 2),
            PSABlock(64, 1.0, 8, True),
            Conv(64, 64, 3, 2),
            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=2,
                stride=2,
                padding=0,
                bias=True,
            ),

            nn.Conv2d(
                in_channels=128,
                out_channels=latent_dim,
                kernel_size=2,
                stride=2,
                padding=0,
                bias=True,
            ),
        )

    def forward(self, x):

        x = self.model_backbone(x) # [B, 64, 20, 20]

        # Slot Attention owns float32 learned priors, embeddings, and
        # normalization parameters. Keep its complete iterative routing path
        # in float32 so AMP cannot produce float16 patch updates for float32
        # slots. The following convolutional encoder path remains AMP-eligible.
        with torch.autocast(device_type=x.device.type, enabled=False):
            slot_out = self.slot_model(x.float())

        target_tokens = slot_out["teacher_tokens"] # [B, N, C]
        reconstructed_tokens = slot_out["reconstruction"] # [B, N, C]

        slot_types = slot_out["slot_types"] # [B, N] 0=object, 1=background, 2=register
        alpha_masks = slot_out["alpha_masks"] # [B, N, H, W]
        
        latent = self.model(slot_out["reconstruction_map_chw"])

        return  latent , target_tokens, reconstructed_tokens, slot_types, alpha_masks



class YOLOv11BackboneVariantV75(nn.Module):
    def __init__(self, in_channels=3, latent_dim=1024):
        super().__init__()

        self.stage1 = Conv(in_channels, 8, 3, 2)
        # 640 -> 320

        self.stage2 = Conv(8, 16, 3, 2)
        # 320 -> 160

        self.stage3 = Conv(16, 32, 3, 2)
        # 160 -> 80

        self.stage4 = Conv(32, 64, 3, 2)
        # 80 -> 40

        self.stage5 = Conv(64, 64, 3, 2)
        # 40 -> 20

        # Regional attention block
        self.regional_attention = ABlock(
            dim=64,
            num_heads=8,
            mlp_ratio=1.2,
            area=4,
        )

        self.stage6 = Conv(64, 64, 3, 2)
        # 20 -> 10

        self.global_context = PSABlock(
            c=64,
            attn_ratio=1.0,
            num_heads=8,
            shortcut=True,
        )

        self.stage7 = Conv(64, 64, 3, 2)
        # 10 -> 5


        self.latent_tail = nn.Sequential(
            Conv(64, 128, 3, 2),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(
                128,
                latent_dim,
                kernel_size=1,
                stride=1,
            ),
        )

        self.slot_feature_teacher_dim = 192

        slot_config = ObjectCentricModelConfig(
            patch_feature_extractor="v2",
            patch_mask_ratio=0.1,
            feature_dim=self.slot_feature_teacher_dim,
            num_object_slots=16,
            num_background_slots=2,
            num_register_slots=1,
            num_iterations=2,
            num_attention_heads=8,
            decoder_hidden_dim=32,
            diffusion_max_steps=2,
            diffusion_steps=2,
            use_slot_correction=False,
        )

        self.slot_model = SlotAttentionObjectCentricModelV2(slot_config)


    def forward(self, x):

        x = self.stage1(x)
        # [B,8,320,320]

        x = self.stage2(x)
        # [B,16,160,160]

        f8 = self.stage3(x)
        # [B,32,80,80]

        f16 = self.stage4(f8)
        # [B,64,40,40]

        f32 = self.stage5(f16)
        # [B,64,20,20]

        f32 = self.regional_attention(f32)
        # [B,64,20,20]

        f64 = self.stage6(f32)
        # [B,64,10,10]

        f64 = self.global_context(f64)
        # [B,64,10,10]

        f128 = self.stage7(f64)
        # [B,64,5,5]

        latent = self.latent_tail(f128)
        # [B,latent_dim,1,1]

        f16_at_20 = F.interpolate(
            f16,
            size=f32.shape[-2:],
            mode="bilinear",
            align_corners=False,
        ) # [B,64,20,20]

        f64_at_20 = F.interpolate(
            f64,
            size=f32.shape[-2:],
            mode="bilinear",
            align_corners=False,
        ) # [B,64,20,20]

        # Fixed multiscale feature target for Phase 3.
        #
        # No randomly initialized frozen fusion module.
        slot_teacher_features = torch.cat(
            [
                f16_at_20,
                f32,
                f64_at_20,
            ],
            dim=1,
        )
        # [B,64+64+64,20,20]
        # [B,192,20,20]

        # return f8, f16, f32, f64, f128, latent, slot_teacher_features
        with torch.autocast(device_type=slot_teacher_features.device.type, enabled=False):
            slot_out = self.slot_model(slot_teacher_features.float())


        target_tokens = slot_out["slot_teacher_tokens"] # [B, N, C]
        reconstructed_tokens = slot_out["slot_teacher_reconstructed_tokens"] # [B, N, C]

        slot_types = slot_out["slot_types"] # [B, N]
        alpha_masks = slot_out["alpha_masks"] # [B, N, H, W]


        return latent , target_tokens, reconstructed_tokens, slot_types, alpha_masks


class YOLOv11BackboneVariantV76(nn.Module):
    def __init__(self, in_channels=3, latent_dim=1024):
        super().__init__()

        self.stage1 = Conv(in_channels, 8, 3, 2)
        # 640 -> 320

        self.stage2 = Conv(8, 16, 3, 2)
        # 320 -> 160

        self.stage3 = Conv(16, 32, 3, 2)
        # 160 -> 80

        self.stage4 = Conv(32, 64, 3, 2)
        # 80 -> 40

        self.stage5 = Conv(64, 64, 3, 2)
        # 40 -> 20

        self.stage6 = Conv(64, 64, 3, 2)
        # 20 -> 10

        self.global_context = PSABlock(
            c=64,
            attn_ratio=1.0,
            num_heads=8,
            shortcut=True,
        )

        self.stage7 = Conv(64, 64, 3, 2)
        # 10 -> 5


        self.latent_tail = nn.Sequential(
            Conv(64, 128, 3, 2),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(
                128,
                latent_dim,
                kernel_size=1,
                stride=1,
            ),
        )

        self.slot_feature_teacher_dim = 64

        slot_config = ObjectCentricModelConfig(
            patch_feature_extractor="v2",
            patch_mask_ratio=0.1,
            feature_dim=self.slot_feature_teacher_dim,
            num_object_slots=6,
            num_background_slots=1,
            num_register_slots=1,
            num_iterations=2,
            num_attention_heads=8,
            decoder_hidden_dim=32,
            diffusion_max_steps=2,
            diffusion_steps=2,
            use_slot_correction=False,
        )

        self.slot_model = SlotAttentionObjectCentricModelV2(slot_config)


    def forward(self, x):

        x = self.stage1(x)
        # [B,8,320,320]

        x = self.stage2(x)
        # [B,16,160,160]

        f8 = self.stage3(x)
        # [B,32,80,80]

        f16 = self.stage4(f8)
        # [B,64,40,40]

        f32 = self.stage5(f16)
        # [B,64,20,20]


        f32 = self.global_context(f32)
        # [B,64,20,20] 

        with torch.autocast(device_type=f32.device.type, enabled=False):
            slot_out = self.slot_model(f32.float())

        f64 = self.stage6( slot_out["slot_teacher_reconstructed_map_chw"])
        # [B,64,10,10]

        f64 = self.global_context(f64)
        # [B,64,10,10]

        f128 = self.stage7(f64)
        # [B,64,5,5]

        latent = self.latent_tail(f128)
        # [B,latent_dim,1,1]

        target_tokens = slot_out["slot_teacher_tokens"] # [B, N, C]
        reconstructed_tokens = slot_out["slot_teacher_reconstructed_tokens"] # [B, N, C]

        slot_types = slot_out["slot_types"] # [B, N]
        alpha_masks = slot_out["alpha_masks"] # [B, N, H, W]


        return (
            latent,
            target_tokens,
            reconstructed_tokens,
            slot_types,
            alpha_masks,
            slot_out["slots"],
            slot_out["primary_assignments"],
        )


class YOLOv11BackboneVariantV32Spatial(nn.Module):
    """Preserve the stride-32 encoder feature grid as the latent tensor."""

    def __init__(self, in_channels: int = 3, latent_dim: int = 32) -> None:
        super().__init__()
        self.model = nn.Sequential(
            Conv(in_channels, 8, 3, 2),
            Conv(8, 16, 3, 2),
            Conv(16, 32, 3, 2),
            Conv(32, 64, 3, 2),
            Conv(64, latent_dim, 3, 2),
            PSABlock(latent_dim, 0.5, 4, True),
        )

    def forward(self, image: Tensor) -> Tensor:
        return self.model(image)


def _build_progressive_stage_channels(
    latent_dim: int,
    output_channels: int,
    num_stages: int,
) -> list[int]:
    """Create a gradual channel schedule for progressive decoder stages.

    Each entry describes the output-channel count of one spatial decoder
    stage. The schedule begins at ``latent_dim``, grows by powers of two, and
    finishes at exactly ``output_channels``. Growth levels are distributed as
    evenly as possible across ``num_stages``; repeated channel counts are
    intentional because they avoid increasing channel width too early at
    expensive spatial resolutions.

    This helper only constructs model configuration during ``__init__``. It
    does not process tensors and adds no inference-time operations.

    Args:
        latent_dim: Number of channels in the latent input. Must be positive.
        output_channels: Required channels in the final decoder output. It
            must be greater than or equal to ``latent_dim``.
        num_stages: Number of spatial decoder stages, including the initial
            stage that generates the first feature map. Must be positive.

    Returns:
        A list of ``num_stages`` non-decreasing channel counts. Its final
        entry is always exactly ``output_channels``.

    Raises:
        ValueError: If a dimension is non-positive or if ``output_channels``
            is smaller than ``latent_dim``.

    Example:
        A six-stage decoder growing from 32 latent channels to 128 output
        channels receives the following schedule:

        >>> _build_progressive_stage_channels(32, 128, 6)
        [32, 32, 32, 64, 64, 128]
    """
    if latent_dim < 1:
        raise ValueError(f"latent_dim must be positive, got {latent_dim}.")
    if output_channels < latent_dim:
        raise ValueError(
            "output_channels must be greater than or equal to latent_dim, "
            f"got {output_channels} and {latent_dim}."
        )
    if num_stages < 1:
        raise ValueError(f"num_stages must be positive, got {num_stages}.")
    if num_stages == 1:
        return [output_channels]

    # Number of channel doublings needed to reach or pass the target width.
    growth_levels = math.ceil(math.log2(output_channels / latent_dim))
    channels: list[int] = []
    for stage_index in range(num_stages):
        # Map the spatial stage onto a channel-growth level. Using floor keeps
        # channels narrow until the next complete growth level is reached.
        level = math.floor(stage_index * growth_levels / (num_stages - 1))
        channels.append(min(output_channels, latent_dim * (2**level)))

    # Handle non-power-of-two targets such as 96 channels exactly.
    channels[-1] = output_channels
    return channels



def _build_progressive_reduction_stage_channels(
    latent_dim: int,
    output_channels: int,
    num_stages: int,
) -> list[int]:
    """Create the reverse of the progressive V5 channel-growth schedule.

    Each entry is the output-channel count of one spatial decoder stage. The
    schedule starts at ``latent_dim``, progressively halves channel width, and
    finishes at exactly ``output_channels``. Reductions occur early enough to
    mirror the increasing schedule in reverse, limiting wide channel tensors
    at the largest and most expensive spatial resolutions.

    This helper only builds decoder configuration during ``__init__`` and adds
    no inference-time operations.

    Args:
        latent_dim: Number of channels entering the decoder. It must be
            greater than or equal to ``output_channels``.
        output_channels: Required number of channels in the final output.
        num_stages: Number of spatial decoder stages, including the initial
            learned seed stage.

    Returns:
        A non-increasing list containing one channel count per stage. The last
        entry is always exactly ``output_channels``.

    Example:
        Reversing a five-stage 64-to-256 growth schedule gives:

        >>> _build_progressive_reduction_stage_channels(256, 64, 5)
        [256, 128, 128, 64, 64]
    """

    if latent_dim < 1:
        raise ValueError(f"latent_dim must be positive, got {latent_dim}.")
    if output_channels < 1:
        raise ValueError(
            f"output_channels must be positive, got {output_channels}."
        )
    if latent_dim < output_channels:
        raise ValueError(
            "latent_dim must be greater than or equal to output_channels, "
            f"got {latent_dim} and {output_channels}."
        )
    if num_stages < 1:
        raise ValueError(f"num_stages must be positive, got {num_stages}.")
    if num_stages == 1:
        return [output_channels]

    reduction_levels = math.ceil(math.log2(latent_dim / output_channels))
    channels: list[int] = []
    for stage_index in range(num_stages):
        # Ceil applies reductions toward the beginning of the spatial path.
        # This is the temporal reverse of V5 growth, which uses floor to delay
        # channel increases until later stages.
        level = math.ceil(
            stage_index * reduction_levels / (num_stages - 1)
        )
        channels.append(
            max(output_channels, latent_dim // (2**level))
        )

    # Support ratios that are not exact powers of two without undershooting
    # or overshooting the requested final channel count.
    channels[-1] = output_channels
    return channels


def _build_contract_expand_stage_channels(
    latent_dim: int,
    output_channels: int,
    num_stages: int,
) -> list[int]:
    """Build a channel hourglass for progressive spatial reconstruction.

    The schedule halves channels whenever possible, but reserves enough
    remaining spatial stages to reach ``output_channels`` using at most one
    channel doubling per stage. The final stage is always exactly the requested
    output width. This avoids holding every spatial stage at the final width
    while also preventing an unrecoverably narrow channel bottleneck.

    Args:
        latent_dim: Number of channels in the 1x1 latent tensor.
        output_channels: Required channels in the final feature map.
        num_stages: Number of learned spatial stages, including the seed.

    Returns:
        One channel count per spatial stage. Values contract toward the
        narrowest safe width and expand again when required to reach the final
        output width.

    Examples:
        A 20x20 decoder has three stages at 5x5, 10x10, and 20x20::

            >>> _build_contract_expand_stage_channels(256, 128, 3)
            [128, 64, 128]

        An 80x80 decoder has five stages and can contract further::

            >>> _build_contract_expand_stage_channels(256, 64, 5)
            [128, 64, 32, 32, 64]
    """

    if latent_dim < 1:
        raise ValueError(f"latent_dim must be positive, got {latent_dim}.")
    if output_channels < 1:
        raise ValueError(
            f"output_channels must be positive, got {output_channels}."
        )
    if num_stages < 1:
        raise ValueError(f"num_stages must be positive, got {num_stages}.")
    if num_stages == 1:
        return [output_channels]

    channels: list[int] = []
    previous_channels = latent_dim
    for stage_index in range(num_stages):
        remaining_stages = num_stages - stage_index - 1
        if remaining_stages == 0:
            stage_channels = output_channels
        else:
            halved_channels = max(1, previous_channels // 2)
            # If R stages remain, C must be at least ceil(target / 2**R)
            # so repeated doubling can still reach the requested output.
            minimum_recoverable_channels = math.ceil(
                output_channels / (2**remaining_stages)
            )
            stage_channels = max(
                halved_channels,
                minimum_recoverable_channels,
            )

        channels.append(stage_channels)
        previous_channels = stage_channels

    return channels


class TransposeDecoderV4(nn.Module):
    """Progressive 3x3 decoder with lightweight high-resolution stages."""

    def __init__(self, latent_dim: int, output_spec: FeatureSpec) -> None:
        super().__init__()
        self.output_spec = output_spec

        if latent_dim <= 0:
            raise ValueError(f"latent_dim must be positive, got {latent_dim}.")
        if output_spec.channels < latent_dim:
            raise ValueError(
                "TransposeDecoderV3 requires output channels to be greater "
                f"than or equal to latent_dim, got {output_spec.channels} "
                f"and {latent_dim}."
            )

        target_extent = max(output_spec.height, output_spec.width)
        generated_extent = max(4, 2 ** math.ceil(math.log2(target_extent)))
        num_spatial_stages = int(math.log2(generated_extent)) - 1
        stage_channels = _build_progressive_stage_channels(
            latent_dim=latent_dim,
            output_channels=output_spec.channels,
            num_stages=num_spatial_stages,
        )

        # A 3x3 transpose convolution with stride 2 and output_padding 1
        # expands the 1x1 latent map directly to 4x4.
        layers: list[nn.Module] = [
            nn.ConvTranspose2d(
                latent_dim,
                stage_channels[0],
                kernel_size=3,
                stride=2,
                padding=0,
                output_padding=1,
                bias=True,
            )
        ]
        if num_spatial_stages > 1:
            layers.append(nn.ReLU(inplace=True))

        channel_pairs = list(zip(stage_channels[:-1], stage_channels[1:]))
        for index, (in_channels, out_channels) in enumerate(channel_pairs):
            layers.append(
                nn.ConvTranspose2d(
                    in_channels,
                    out_channels,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    output_padding=1,
                    # Every output channel can combine every input channel.
                    # Grouped high-resolution stages caused the measured A-loss
                    # plateau by exposing only 1/64 of these connections.
                    groups=1,
                    bias=True,
                )
            )
            if index < len(channel_pairs) - 1:
                layers.append(nn.ReLU(inplace=True))

        self.stage_channels = tuple(stage_channels)
        self.network = nn.Sequential(*layers)

    def forward(self, latent: Tensor) -> Tensor:
        output = self.network(latent)
        target_size = (self.output_spec.height, self.output_spec.width)
        if output.shape[-2:] != target_size:
            output = F.interpolate(
                output,
                size=target_size,
                mode="bilinear",
                align_corners=False,
            )
        return output



class TransposeDecoderV5(nn.Module):
    """Generate square power-of-two and odd-base feature maps exactly.

    Power-of-two targets retain the V4 spatial architecture::

        1 -> 4 -> 8 -> 16 -> ... -> target

    A non-power-of-two target divisible by two is decomposed into an odd base
    multiplied by a power of two. The decoder learns the odd-sized seed
    directly and then doubles it until it reaches the requested extent. For
    example, 80 is ``5 * 2**4``, which produces::

        1 -> 5 -> 10 -> 20 -> 40 -> 80

    This avoids generating a larger power-of-two map and resizing it back to
    the requested shape. Every channel-changing stage remains dense
    (``groups=1``), as in V4.
    """

    def __init__(self, latent_dim: int, output_spec: FeatureSpec) -> None:
        super().__init__()
        self.output_spec = output_spec

        if latent_dim <= 0:
            raise ValueError(f"latent_dim must be positive, got {latent_dim}.")
        if output_spec.channels < latent_dim:
            raise ValueError(
                "TransposeDecoderV5 requires output channels to be greater "
                f"than or equal to latent_dim, got {output_spec.channels} "
                f"and {latent_dim}."
            )
        if output_spec.height != output_spec.width:
            raise ValueError(
                "TransposeDecoderV5 requires a square output so it can reach "
                "the requested size without interpolation, got "
                f"{output_spec.height}x{output_spec.width}."
            )

        target_extent = output_spec.height
        if target_extent < 4:
            raise ValueError(
                "TransposeDecoderV5 requires an output extent of at least 4, "
                f"got {target_extent}."
            )

        power_of_two_target = is_power_of_two(target_extent)
        if power_of_two_target:
            seed_extent = 4
            num_doublings = int(math.log2(target_extent)) - 2
        else:
            if target_extent % 2 != 0:
                raise ValueError(
                    "TransposeDecoderV5 requires the output extent to be a "
                    "power of two or divisible by 2, got "
                    f"{target_extent}."
                )

            # Remove every factor of two. The remaining odd factor is the
            # smallest exact seed from which repeated doubling reaches the
            # target. For 80 this yields a 5x5 seed and four doublings.
            seed_extent = target_extent
            num_doublings = 0
            while seed_extent % 2 == 0:
                seed_extent //= 2
                num_doublings += 1

            if seed_extent == 1:
                raise RuntimeError(
                    "Internal V5 extent decomposition failed for a "
                    "non-power-of-two target."
                )

        num_spatial_stages = num_doublings + 1
        stage_channels = _build_progressive_stage_channels(
            latent_dim=latent_dim,
            output_channels=output_spec.channels,
            num_stages=num_spatial_stages,
        )

        if power_of_two_target:
            # Match V4 exactly: a dense 3x3 transposed convolution maps the
            # latent 1x1 tensor to the initial 4x4 feature map.
            first_stage = nn.ConvTranspose2d(
                latent_dim,
                stage_channels[0],
                kernel_size=3,
                stride=2,
                padding=0,
                output_padding=1,
                groups=1,
                bias=True,
            )
        else:
            # A stride-1 transposed convolution maps 1x1 directly to the odd
            # seed extent. For an 80x80 target, kernel_size=5 creates 5x5.
            first_stage = nn.ConvTranspose2d(
                latent_dim,
                stage_channels[0],
                kernel_size=seed_extent,
                stride=1,
                padding=0,
                output_padding=0,
                groups=1,
                bias=True,
            )

        layers: list[nn.Module] = [first_stage]
        if num_spatial_stages > 1:
            layers.append(nn.ReLU(inplace=True))

        channel_pairs = list(zip(stage_channels[:-1], stage_channels[1:]))
        for index, (in_channels, out_channels) in enumerate(channel_pairs):
            layers.append(
                nn.ConvTranspose2d(
                    in_channels,
                    out_channels,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    output_padding=1,
                    groups=1,
                    bias=True,
                )
            )
            if index < len(channel_pairs) - 1:
                layers.append(nn.ReLU(inplace=True))

        self.seed_extent = seed_extent
        self.stage_channels = tuple(stage_channels)
        self.model = nn.Sequential(*layers)

    def forward(self, latent: Tensor) -> Tensor:
        output = self.model(latent)
        expected_size = (self.output_spec.height, self.output_spec.width)
        if output.shape[-2:] != expected_size:
            raise RuntimeError(
                "TransposeDecoderV5 failed to generate its requested output "
                f"size {expected_size}; got {output.shape[-2:]}."
            )
        return output


class TransposeDecoderV6(nn.Module):
    """Increase spatial size while adapting channel width progressively.

    V6 includes both channel directions. When ``latent_dim`` is smaller than
    the requested output channels, it uses V5's progressive growth schedule.
    When ``latent_dim`` is greater than or equal to the output channels, it
    uses the reverse progressive reduction schedule. Power-of-two spatial
    targets retain V4's ``1 -> 4`` seed path; even non-power-of-two targets
    use V5's exact odd-base path and therefore require no interpolation.

    For a 256-channel latent tensor and a 64x80x80 output, the complete learned
    schedule is::

        spatial:  1 ->   5 ->  10 ->  20 -> 40 -> 80
        channels: 256 -> 256 -> 128 -> 128 -> 64 -> 64

    All transposed convolutions use ``groups=1`` for dense channel mixing.
    """

    def __init__(self, latent_dim: int, output_spec: FeatureSpec) -> None:
        super().__init__()
        self.output_spec = output_spec

        if latent_dim <= 0:
            raise ValueError(f"latent_dim must be positive, got {latent_dim}.")
        if output_spec.channels <= 0:
            raise ValueError(
                "TransposeDecoderV6 requires positive output channels, got "
                f"{output_spec.channels}."
            )
        if output_spec.height != output_spec.width:
            raise ValueError(
                "TransposeDecoderV6 requires a square output so it can reach "
                "the requested size without interpolation, got "
                f"{output_spec.height}x{output_spec.width}."
            )

        target_extent = output_spec.height
        if target_extent < 4:
            raise ValueError(
                "TransposeDecoderV6 requires an output extent of at least 4, "
                f"got {target_extent}."
            )

        power_of_two_target = is_power_of_two(target_extent)
        if power_of_two_target:
            seed_extent = 4
            num_doublings = int(math.log2(target_extent)) - 2
        else:
            if target_extent % 2 != 0:
                raise ValueError(
                    "TransposeDecoderV6 requires the output extent to be a "
                    "power of two or divisible by 2, got "
                    f"{target_extent}."
                )

            # Factor target_extent into odd_seed * 2**num_doublings. This
            # reaches targets such as 80 exactly through 5, 10, 20, 40, 80.
            seed_extent = target_extent
            num_doublings = 0
            while seed_extent % 2 == 0:
                seed_extent //= 2
                num_doublings += 1

            if seed_extent == 1:
                raise RuntimeError(
                    "Internal V6 extent decomposition failed for a "
                    "non-power-of-two target."
                )

        num_spatial_stages = num_doublings + 1
        if latent_dim < output_spec.channels:
            stage_channels = _build_progressive_stage_channels(
                latent_dim=latent_dim,
                output_channels=output_spec.channels,
                num_stages=num_spatial_stages,
            )
            self.channel_direction = "growth"
        else:
            stage_channels = _build_progressive_reduction_stage_channels(
                latent_dim=latent_dim,
                output_channels=output_spec.channels,
                num_stages=num_spatial_stages,
            )
            self.channel_direction = "reduction"

        if power_of_two_target:
            first_stage = nn.ConvTranspose2d(
                latent_dim,
                stage_channels[0],
                kernel_size=3,
                stride=2,
                padding=0,
                output_padding=1,
                groups=1,
                bias=True,
            )
        else:
            first_stage = nn.ConvTranspose2d(
                latent_dim,
                stage_channels[0],
                kernel_size=seed_extent,
                stride=1,
                padding=0,
                output_padding=0,
                groups=1,
                bias=True,
            )

        layers: list[nn.Module] = [first_stage]
        if num_spatial_stages > 1:
            layers.append(nn.ReLU(inplace=True))

        channel_pairs = list(zip(stage_channels[:-1], stage_channels[1:]))
        for index, (in_channels, out_channels) in enumerate(channel_pairs):
            layers.append(
                nn.ConvTranspose2d(
                    in_channels,
                    out_channels,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    output_padding=1,
                    groups=1,
                    bias=True,
                )
            )
            if index < len(channel_pairs) - 1:
                layers.append(nn.ReLU(inplace=True))

        self.seed_extent = seed_extent
        self.stage_channels = tuple(stage_channels)
        self.model = nn.Sequential(*layers)

    def forward(self, latent: Tensor) -> Tensor:
        output = self.model(latent)
        expected_size = (self.output_spec.height, self.output_spec.width)
        if output.shape[-2:] != expected_size:
            raise RuntimeError(
                "TransposeDecoderV6 failed to generate its requested output "
                f"size {expected_size}; got {output.shape[-2:]}."
            )
        return output


class TransposeDecoderV9(nn.Module):
    """Minimum-cost hourglass decoder with an at-most-32-channel seed.

    V9 prioritizes parameters and latency. If ``latent_dim`` is at least 32,
    the complete latent tensor maps directly into a learned 32-channel spatial
    seed. If the latent is narrower than 32 channels, V9 keeps that width and
    lets the recoverable hourglass schedule determine all following stages.

    With a 256-channel latent, the requested reference paths are::

        FeatureSpec(128, 20, 20)
        spatial:   1 ->  5 -> 10 ->  20
        channels: 256 -> 32 -> 64 -> 128

        FeatureSpec(64, 80, 80)
        spatial:   1 ->  5 -> 10 -> 20 -> 40 -> 80
        channels: 256 -> 32 -> 16 -> 16 -> 32 -> 64

    Every convolution uses ``groups=1``. Spatial growth remains fully learned
    and exact, with no interpolation or sub-pixel rearrangement.
    """

    maximum_seed_channels = 32

    def __init__(self, latent_dim: int, output_spec: FeatureSpec) -> None:
        super().__init__()
        self.output_spec = output_spec

        if latent_dim <= 0:
            raise ValueError(f"latent_dim must be positive, got {latent_dim}.")
        if output_spec.channels <= 0:
            raise ValueError(
                "TransposeDecoderV9 requires positive output channels, got "
                f"{output_spec.channels}."
            )
        if output_spec.height != output_spec.width:
            raise ValueError(
                "TransposeDecoderV9 requires a square output so it can reach "
                "the requested size without interpolation, got "
                f"{output_spec.height}x{output_spec.width}."
            )

        target_extent = output_spec.height
        if target_extent < 4:
            raise ValueError(
                "TransposeDecoderV9 requires an output extent of at least 4, "
                f"got {target_extent}."
            )

        seed_channels = min(latent_dim, self.maximum_seed_channels)
        power_of_two_target = is_power_of_two(target_extent)
        if power_of_two_target:
            seed_extent = 4
            num_doublings = int(math.log2(target_extent)) - 2
        else:
            if target_extent % 2 != 0:
                raise ValueError(
                    "TransposeDecoderV9 requires the output extent to be a "
                    "power of two or divisible by 2, got "
                    f"{target_extent}."
                )

            seed_extent = target_extent
            num_doublings = 0
            while seed_extent % 2 == 0:
                seed_extent //= 2
                num_doublings += 1

            if seed_extent == 1:
                raise RuntimeError(
                    "Internal V9 extent decomposition failed for a "
                    "non-power-of-two target."
                )

        num_spatial_stages = num_doublings + 1
        if num_spatial_stages == 1:
            stage_channels = [output_spec.channels]
        else:
            stage_channels = [seed_channels]
            stage_channels.extend(
                _build_contract_expand_stage_channels(
                    latent_dim=seed_channels,
                    output_channels=output_spec.channels,
                    num_stages=num_spatial_stages - 1,
                )
            )

        if power_of_two_target:
            first_stage = nn.ConvTranspose2d(
                latent_dim,
                stage_channels[0],
                kernel_size=3,
                stride=2,
                padding=0,
                output_padding=1,
                groups=1,
                bias=True,
            )
        else:
            first_stage = nn.ConvTranspose2d(
                latent_dim,
                stage_channels[0],
                kernel_size=seed_extent,
                stride=1,
                padding=0,
                output_padding=0,
                groups=1,
                bias=True,
            )

        layers: list[nn.Module] = [first_stage]
        if num_spatial_stages > 1:
            layers.append(nn.ReLU(inplace=True))

        channel_pairs = list(zip(stage_channels[:-1], stage_channels[1:]))
        for index, (in_channels, out_channels) in enumerate(channel_pairs):
            layers.append(
                nn.ConvTranspose2d(
                    in_channels,
                    out_channels,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    output_padding=1,
                    groups=1,
                    bias=True,
                )
            )
            if index < len(channel_pairs) - 1:
                layers.append(nn.ReLU(inplace=True))

        self.latent_dim = latent_dim
        self.seed_channels = seed_channels
        self.seed_extent = seed_extent
        self.stage_channels = tuple(stage_channels)
        self.model = nn.Sequential(*layers)

    def forward(self, latent: Tensor) -> Tensor:
        if (
            latent.ndim != 4
            or latent.shape[1] != self.latent_dim
            or latent.shape[-2:] != (1, 1)
        ):
            raise ValueError(
                "TransposeDecoderV9 expects a latent tensor shaped "
                f"[B, {self.latent_dim}, 1, 1], got {tuple(latent.shape)}."
            )

        output = self.model(latent)
        expected_size = (self.output_spec.height, self.output_spec.width)
        if output.shape[-2:] != expected_size:
            raise RuntimeError(
                "TransposeDecoderV9 failed to generate its requested output "
                f"size {expected_size}; got {output.shape[-2:]}."
            )
        return output


class SpatialDecoderV6(nn.Module):
    """Decode a spatial latent without recreating positions from a 1x1 seed."""

    def __init__(
        self,
        latent_dim: int,
        latent_extent: int,
        output_spec: FeatureSpec,
    ) -> None:
        super().__init__()
        if latent_dim < 1 or latent_extent < 1:
            raise ValueError("Spatial decoder latent dimensions must be positive.")
        if output_spec.height != output_spec.width:
            raise ValueError("SpatialDecoderV6 requires square output maps.")
        if output_spec.height < latent_extent:
            raise ValueError(
                "SpatialDecoderV6 cannot downsample its latent grid; "
                f"received {latent_extent} -> {output_spec.height}."
            )
        if output_spec.height % latent_extent != 0:
            raise ValueError("Spatial decoder output size must divide the latent size exactly.")

        ratio = output_spec.height // latent_extent
        if not is_power_of_two(ratio):
            raise ValueError(
                "Spatial decoder output/latent ratio must be a power of two; "
                f"received {ratio}."
            )

        layers: list[nn.Module] = [
            nn.Conv2d(
                latent_dim,
                latent_dim,
                kernel_size=3,
                stride=1,
                padding=1,
                groups=1,
                bias=True,
            ),
            nn.ReLU(inplace=True),
        ]
        current_channels = latent_dim
        current_extent = latent_extent
        while current_extent < output_spec.height:
            next_extent = current_extent * 2
            is_final = next_extent == output_spec.height
            next_channels = output_spec.channels if is_final else latent_dim
            layers.extend(
                [
                    nn.Upsample(
                        scale_factor=2.0,
                        mode="bilinear",
                        align_corners=False,
                    ),
                    nn.Conv2d(
                        current_channels,
                        next_channels,
                        kernel_size=3,
                        stride=1,
                        padding=1,
                        groups=1,
                        bias=True,
                    ),
                ]
            )
            if not is_final:
                layers.append(nn.ReLU(inplace=True))
            current_channels = next_channels
            current_extent = next_extent

        if current_extent == latent_extent:
            layers.append(
                nn.Conv2d(
                    current_channels,
                    output_spec.channels,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                    groups=1,
                    bias=True,
                )
            )

        self.latent_extent = latent_extent
        self.output_spec = output_spec
        self.model = nn.Sequential(*layers)

    def forward(self, latent: Tensor) -> Tensor:
        expected_latent_size = (self.latent_extent, self.latent_extent)
        if latent.shape[-2:] != expected_latent_size:
            raise ValueError(
                f"Expected spatial latent size {expected_latent_size}, "
                f"got {tuple(latent.shape[-2:])}."
            )
        output = self.model(latent)
        expected_output_size = (self.output_spec.height, self.output_spec.width)
        if output.shape[-2:] != expected_output_size:
            raise RuntimeError(
                f"Spatial decoder expected {expected_output_size}, "
                f"got {tuple(output.shape[-2:])}."
            )
        return output


class AsymmetricLogicalAutoencoder(nn.Module):
    """A = {shared encoder E, independent decoders G1, G2, G3}."""

    def __init__(
        self,
        image_size: int,
        output_specs: Sequence[FeatureSpec],
        latent_dim: int = 256,
        encoder_base_channels: int = 32,
        decoder_base_channels: int = 32,
        max_channels: int = 256,
        architecture: str = GLOBAL_LATENT_AUTOENCODER_ARCHITECTURE,
    ) -> None:
        super().__init__()
        if len(output_specs) != 3:
            raise ValueError("A requires exactly three decoder output specifications.")

        self.architecture = architecture
        if architecture == GLOBAL_LATENT_AUTOENCODER_ARCHITECTURE:
            self.encoder = YOLOv11BackboneVariantV76(
                in_channels=3,
                latent_dim=latent_dim,
            )
            self.decoders = nn.ModuleList(
                [
                    TransposeDecoderV9(
                        latent_dim=latent_dim,
                        output_spec=spec,
                    )
                    for spec in output_specs
                ]
            )
        elif architecture == SPATIAL_LATENT_AUTOENCODER_ARCHITECTURE:
            latent_extent = image_size // 32
            self.encoder = YOLOv11BackboneVariantV32Spatial(
                in_channels=3,
                latent_dim=latent_dim,
            )
            self.decoders = nn.ModuleList(
                [
                    SpatialDecoderV6(
                        latent_dim=latent_dim,
                        latent_extent=latent_extent,
                        output_spec=spec,
                    )
                    for spec in output_specs
                ]
            )
        else:
            raise ValueError(f"Unsupported autoencoder architecture: {architecture}")

    def forward_with_slot_output(
        self,
        image: Tensor,
    ) -> tuple[tuple[Tensor, Tensor, Tensor], dict[str, Tensor] | None]:
        """Return A maps plus V73 Slot Attention outputs when available."""
        encoder_output = self.encoder(image)
        slot_output: dict[str, Tensor] | None = None
        if isinstance(encoder_output, tuple):
            if len(encoder_output) == 5:
                latent, target_tokens, reconstructed_tokens, slot_types, alpha_masks = encoder_output
                slots = None
                primary_assignments = None
            elif len(encoder_output) == 7:
                (
                    latent,
                    target_tokens,
                    reconstructed_tokens,
                    slot_types,
                    alpha_masks,
                    slots,
                    primary_assignments,
                ) = encoder_output
            else:
                raise RuntimeError(
                    "Slot-enabled encoders must return five legacy values or "
                    "seven values including slots and primary assignments."
                )
            slot_output = {
                "teacher_tokens": target_tokens,
                "reconstruction": reconstructed_tokens,
                "slot_types": slot_types,
                "alpha_masks": alpha_masks,
            }
            if slots is not None and primary_assignments is not None:
                slot_output["slots"] = slots
                slot_output["assign"] = primary_assignments
                slot_output["primary_assignments"] = primary_assignments
        else:
            latent = encoder_output
        outputs = tuple(decoder(latent) for decoder in self.decoders)
        return outputs, slot_output  # type: ignore[return-value]

    def forward(self, image: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return A feature maps and preserve the established inference API."""
        outputs, _ = self.forward_with_slot_output(image)
        return outputs


# -----------------------------------------------------------------------------
# R2: shape-faithful second reconstruction network
# -----------------------------------------------------------------------------


class ReconstructionResidualBlock(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            stride=1,
            padding=dilation,
            dilation=dilation,
            bias=True,
        )
        self.conv2 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            stride=1,
            padding=dilation,
            dilation=dilation,
            bias=True,
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, inputs: Tensor) -> Tensor:
        output = self.activation(self.conv1(inputs))
        output = self.conv2(output)
        return self.activation(inputs + output)


class LogicalReconstructionNetR2(nn.Module):
    """
    R2 replication.

    The network shares an image stem and produces three progressively more
    contextual feature stages (dilation 1, 2, 4), followed by level-specific
    1x1 projections and exact spatial alignment to A's outputs.
    """

    def __init__(
        self,
        image_size: int,
        output_specs: Sequence[FeatureSpec],
        hidden_channels: int = 128,
    ) -> None:
        super().__init__()
        if len(output_specs) != 3:
            raise ValueError("R2 requires exactly three output specifications.")
        self.output_specs = tuple(output_specs)

        largest_height = max(spec.height for spec in output_specs)
        largest_width = max(spec.width for spec in output_specs)
        if largest_height != largest_width:
            raise ValueError("This replication expects square teacher maps.")
        if image_size % largest_height != 0:
            raise ValueError("Teacher map size must divide the input image size.")

        ratio = image_size // largest_height
        if ratio < 1 or not is_power_of_two(ratio):
            raise ValueError(
                f"Input/map resolution ratio must be a power of two; received {ratio}."
            )

        stem_layers: list[nn.Module] = []
        in_channels = 3
        current_ratio = 1
        while current_ratio < ratio:
            stem_layers.extend(
                [
                    nn.Conv2d(
                        in_channels,
                        hidden_channels,
                        kernel_size=3,
                        stride=2,
                        padding=1,
                        bias=True,
                    ),
                    nn.ReLU(inplace=True),
                ]
            )
            in_channels = hidden_channels
            current_ratio *= 2

        if not stem_layers:
            stem_layers.extend(
                [
                    nn.Conv2d(3, hidden_channels, kernel_size=3, stride=1, padding=1),
                    nn.ReLU(inplace=True),
                ]
            )

        self.stem = nn.Sequential(*stem_layers)
        self.stage1 = ReconstructionResidualBlock(hidden_channels, dilation=1)
        self.stage2 = ReconstructionResidualBlock(hidden_channels, dilation=2)
        self.stage3 = ReconstructionResidualBlock(hidden_channels, dilation=4)
        self.heads = nn.ModuleList(
            [nn.Conv2d(hidden_channels, spec.channels, kernel_size=1) for spec in output_specs]
        )

    def forward(self, image: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        base = self.stem(image)
        stages = (
            self.stage1(base),
            None,
            None,
        )
        level1 = stages[0]
        level2 = self.stage2(level1)
        level3 = self.stage3(level2)
        stage_outputs = (level1, level2, level3)

        outputs: list[Tensor] = []
        for stage, head, spec in zip(stage_outputs, self.heads, self.output_specs):
            output = head(stage)
            target_size = (spec.height, spec.width)
            if output.shape[-2:] != target_size:
                output = F.interpolate(output, size=target_size, mode="bilinear", align_corners=False)
            outputs.append(output)
        return tuple(outputs)  # type: ignore[return-value]



class ContextualResidualR2Head(nn.Module):
    """Add neighboring-stage context before the terminal channel projection.

    The correction starts at exactly zero, so a newly migrated contextual head
    initially computes the same function as its legacy 1x1 projection. The
    3x3 layer is deliberately linear and residual to match the architecture
    proven by the probe-only investigation.
    """

    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__()
        if input_channels < 1 or output_channels < 1:
            raise ValueError("Contextual head channel counts must be positive.")
        self.correction = nn.Conv2d(
            input_channels,
            input_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=1,
            bias=False,
        )
        self.projection = nn.Conv2d(
            input_channels,
            output_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            groups=1,
            bias=True,
        )
        nn.init.zeros_(self.correction.weight)

    def forward(self, features: Tensor) -> Tensor:
        return self.projection(features + self.correction(features))


class LogicalReconstructionNetR2V5(nn.Module):
    """Native-resolution reconstruction from a compact sequential encoder.

    For a 640x640 input, the encoder and selected stage outputs are::

        Conv(3,  8, 3, 4) -> [B,  8, 160, 160]
        Conv(8, 16, 3, 2) -> [B, 16,  80,  80]  stage 1
        Conv(16,32, 3, 2) -> [B, 32,  40,  40]  stage 2
        Conv(32,64, 3, 2) -> [B, 64,  20,  20]  stage 3

    Each selected stage has an independent zero-initialized 3x3 residual
    correction followed by a dense 1x1 output projection. Outputs stay at
    their native resolutions, so the network performs no interpolation or
    transposed convolution.
    """

    def __init__(
        self,
        image_size: int,
        output_specs: Sequence[FeatureSpec],
    ) -> None:
        super().__init__()
        if image_size < 32 or image_size % 32 != 0:
            raise ValueError(
                "image_size must be a positive multiple of 32, "
                f"got {image_size}."
            )
        if len(output_specs) != 3:
            raise ValueError("R2 V5 requires exactly three output specifications.")
        if any(
            spec.channels < 1 or spec.height < 1 or spec.width < 1
            for spec in output_specs
        ):
            raise ValueError("All output feature dimensions must be positive.")

        native_sizes = (
            (image_size // 8, image_size // 8),
            (image_size // 16, image_size // 16),
            (image_size // 32, image_size // 32),
        )
        for index, (spec, native_size) in enumerate(
            zip(output_specs, native_sizes),
            start=1,
        ):
            if (spec.height, spec.width) != native_size:
                raise ValueError(
                    f"R2 V5 output {index} must use its native stage size "
                    f"{native_size}, got {(spec.height, spec.width)}."
                )

        self.image_size = image_size
        self.output_specs = tuple(output_specs)
        self.encoder = nn.Sequential(
            Conv(3, 8, 3, 4),
            Conv(8, 16, 3, 2),
            Conv(16, 32, 3, 2),
            Conv(32, 64, 3, 2),
        )
        self.heads = nn.ModuleList(
            [
                ContextualResidualR2Head(
                    input_channels=stage_channels,
                    output_channels=spec.channels,
                )
                for stage_channels, spec in zip(
                    (16, 32, 64),
                    self.output_specs,
                )
            ]
        )

    def forward(self, image: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        expected_size = (self.image_size, self.image_size)
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError(
                "Expected an RGB image tensor shaped [B, 3, H, W], "
                f"got {tuple(image.shape)}."
            )
        if image.shape[-2:] != expected_size:
            raise ValueError(
                f"Expected spatial size {expected_size}, got {image.shape[-2:]}."
            )

        outputs: list[Tensor] = []
        feature = image
        for index, layer in enumerate(self.encoder):
            feature = layer(feature)
            if index > 0:
                outputs.append(self.heads[index - 1](feature))

        return outputs[0], outputs[1], outputs[2]



# -----------------------------------------------------------------------------
# Dataset preparation and preprocessing
# -----------------------------------------------------------------------------



class NormalImageDataset(Dataset[Tensor]):
    def __init__(self, files: Sequence[Path], transform: transforms.Compose) -> None:
        if not files:
            raise ValueError("NormalImageDataset received an empty file list.")
        self.files = list(files)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> Tensor:
        path = self.files[index]
        try:
            with Image.open(path) as image:
                image = image.convert("RGB")
                return self.transform(image)
        except Exception as error:
            raise RuntimeError(f"Failed to load image: {path}") from error


class PairedNormalImageDataset(Dataset[tuple[Tensor, Tensor]]):
    """Return two photometric views sharing one sampled spatial transform.

    Slot-mask consistency is only valid when both masks refer to the same
    coordinates.  Flips and rotations are sampled once here, then each view
    receives independent colour-only processing.  This keeps the original
    light spatial augmentation while avoiding an invalid same-coordinate mask
    comparison after a different geometric transform.
    """

    def __init__(
        self,
        files: Sequence[Path],
        spatial_transform: transforms.Compose,
        view1_transform: transforms.Compose,
        view2_transform: transforms.Compose,
    ) -> None:
        if not files:
            raise ValueError("PairedNormalImageDataset received an empty file list.")
        self.files = list(files)
        self.spatial_transform = spatial_transform
        self.view1_transform = view1_transform
        self.view2_transform = view2_transform

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        path = self.files[index]
        try:
            with Image.open(path) as source:
                spatial_image = self.spatial_transform(source.convert("RGB"))
                return (
                    self.view1_transform(spatial_image.copy()),
                    self.view2_transform(spatial_image.copy()),
                )
        except Exception as error:
            raise RuntimeError(f"Failed to load image pair: {path}") from error


class SyntheticNormalDataset(Dataset[Tensor]):
    """Structured nominal images for the self-contained smoke run."""

    def __init__(self, length: int, image_size: int, seed: int) -> None:
        self.length = length
        self.image_size = image_size
        self.seed = seed
        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> Tensor:
        rng = random.Random(self.seed + index)
        image = Image.new("RGB", (self.image_size, self.image_size), (210, 210, 210))
        draw = ImageDraw.Draw(image)

        # Three repeated components at stable relative positions.
        radius = max(3, self.image_size // 12)
        y = self.image_size // 2
        for x_fraction in (0.25, 0.50, 0.75):
            x = int(self.image_size * x_fraction) + rng.randint(-1, 1)
            shade = 70 + rng.randint(-5, 5)
            draw.ellipse(
                (x - radius, y - radius, x + radius, y + radius),
                fill=(shade, 100, 150),
                outline=(20, 20, 20),
            )
        return self.transform(image)


class SyntheticPairedNormalDataset(Dataset[tuple[Tensor, Tensor]]):
    """Two-view smoke data with a tiny photometric-only second-view change."""

    def __init__(self, length: int, image_size: int, seed: int) -> None:
        self.base = SyntheticNormalDataset(length=length, image_size=image_size, seed=seed)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        view1 = self.base[index]
        # A uniform intensity shift is deliberately photometric: it preserves
        # every pixel coordinate while exercising two-view Slot consistency.
        return view1, view1.add(0.01)


def discover_normal_images(data_root: Path) -> list[Path]:
    root = data_root.expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {root}")

    candidates = [root]
    if (root / "train" / "good").is_dir():
        candidates.insert(0, root / "train" / "good")
    elif (root / "train").is_dir():
        candidates.insert(0, root / "train")

    selected_root = candidates[0]
    files = sorted(
        path
        for path in selected_root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not files:
        raise FileNotFoundError(
            f"No supported images were found under {selected_root}. "
            f"Supported extensions: {sorted(IMAGE_EXTENSIONS)}"
        )
    return files


def split_files(files: Sequence[Path], validation_fraction: float, seed: int) -> tuple[list[Path], list[Path]]:
    if not 0.0 <= validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in [0, 1).")

    shuffled = list(files)
    random.Random(seed).shuffle(shuffled)
    if validation_fraction == 0.0 or len(shuffled) < 2:
        return shuffled, []

    validation_count = max(1, round(len(shuffled) * validation_fraction))
    validation_count = min(validation_count, len(shuffled) - 1)
    return shuffled[validation_count:], shuffled[:validation_count]


def build_transform(image_size: int, augmentation: str) -> transforms.Compose:
    operations: list[Any] = [
        transforms.Resize((image_size, image_size), interpolation=InterpolationMode.BILINEAR),
    ]

    if augmentation == "light":
        # The paper reports dataset-specific rotations, flips, brightness,
        # contrast and saturation changes. These conservative values are a
        # reproducible default, not a claim about each category's exact policy.
        operations.extend(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(
                    degrees=5.0,
                    interpolation=InterpolationMode.BILINEAR,
                    fill=0,
                ),
                transforms.RandomApply(
                    [
                        transforms.ColorJitter(
                            brightness=0.10,
                            contrast=0.10,
                            saturation=0.10,
                        )
                    ],
                    p=0.5,
                ),
            ]
        )
    elif augmentation != "none":
        raise ValueError(f"Unsupported augmentation policy: {augmentation}")

    operations.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return transforms.Compose(operations)


def build_paired_slot_transforms(
    image_size: int,
    augmentation: str,
) -> tuple[transforms.Compose, transforms.Compose, transforms.Compose]:
    """Build aligned spatial and independent photometric Slot Attention views."""
    spatial_operations: list[Any] = [
        transforms.Resize((image_size, image_size), interpolation=InterpolationMode.BILINEAR),
    ]
    if augmentation == "light":
        spatial_operations.extend(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(
                    degrees=5.0,
                    interpolation=InterpolationMode.BILINEAR,
                    fill=0,
                ),
            ]
        )
    elif augmentation != "none":
        raise ValueError(f"Unsupported augmentation policy: {augmentation}")

    normalize = [
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    view1 = transforms.Compose(normalize)
    # Photometric only: no independent crop, flip, or rotation is allowed
    # here because the two masks are compared at the same grid coordinates.
    view2_operations: list[Any] = []
    if augmentation == "light":
        view2_operations.append(
            transforms.RandomApply(
                [
                    transforms.ColorJitter(
                        brightness=0.10,
                        contrast=0.10,
                        saturation=0.10,
                    )
                ],
                p=0.5,
            )
        )
    view2_operations.extend(normalize)
    return transforms.Compose(spatial_operations), view1, transforms.Compose(view2_operations)


def build_loaders(args: argparse.Namespace) -> tuple[DataLoader[Any], DataLoader[Any] | None]:
    files = discover_normal_images(args.data_root)
    train_files, validation_files = split_files(files, args.validation_fraction, args.seed)

    train_spatial, train_view1, train_view2 = build_paired_slot_transforms(
        args.image_size,
        args.augmentation,
    )
    train_dataset = PairedNormalImageDataset(
        train_files,
        spatial_transform=train_spatial,
        view1_transform=train_view1,
        view2_transform=train_view2,
    )
    validation_spatial, validation_view1, validation_view2 = build_paired_slot_transforms(
        args.image_size,
        "none",
    )
    validation_dataset = (
        PairedNormalImageDataset(
            validation_files,
            spatial_transform=validation_spatial,
            view1_transform=validation_view1,
            view2_transform=validation_view2,
        )
        if validation_files
        else None
    )

    common = {
        "num_workers": args.num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": args.num_workers > 0,
    }
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        **common,
    )
    validation_loader = (
        DataLoader(
            validation_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            drop_last=False,
            **common,
        )
        if validation_dataset is not None
        else None
    )

    print(
        f"Dataset: {len(train_dataset)} normal training images, "
        f"{len(validation_dataset) if validation_dataset is not None else 0} validation images."
    )
    return train_loader, validation_loader


def build_normal_calibration_loader(args: argparse.Namespace) -> DataLoader[Tensor]:
    """Load the normal training split deterministically without augmentation."""
    files = discover_normal_images(args.data_root)
    train_files, _ = split_files(files, args.validation_fraction, args.seed)
    dataset = NormalImageDataset(
        train_files,
        transform=build_transform(args.image_size, "none"),
    )
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
    )


def build_contextual_r2_head_loader(args: argparse.Namespace) -> DataLoader[Tensor]:
    """Build the clean, deterministically shuffled terminal-head loader."""
    files = discover_normal_images(args.data_root)
    train_files, _ = split_files(files, args.validation_fraction, args.seed)
    dataset = NormalImageDataset(
        train_files,
        transform=build_transform(args.image_size, "none"),
    )
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
        generator=generator,
    )


# -----------------------------------------------------------------------------
# Losses, anomaly map, training and validation
# -----------------------------------------------------------------------------


def non_dilutable_reconstruction_loss(
    prediction: Tensor,
    target: Tensor,
    topk_fraction: float,
    mean_weight: float,
    global_worst_weight: float,
    topk_weight: float,
    per_group_worst_weight: float,
) -> Tensor:
    """
    Combine mutually exclusive global and hard-location objectives.

    Channels are reduced to one mean-squared error per spatial location.
    Each spatial location belongs to at most one enabled category. Selection
    proceeds from global worst, to per-image worst, to top-k, and finally to
    the mean of all remaining locations. Disabled categories reserve no
    locations, so a mean-only configuration remains the ordinary full-map
    mean. This prevents sparse residuals from being counted repeatedly while
    preserving explicit hard-location emphasis.
    """
    if prediction.shape != target.shape:
        raise ValueError(
            "Non-dilutable loss requires aligned tensors; "
            f"received {tuple(prediction.shape)} and {tuple(target.shape)}."
        )
    if prediction.ndim != 4:
        raise ValueError(
            "Non-dilutable loss expects BCHW tensors; "
            f"received {tuple(prediction.shape)}."
        )
    if not 0.0 < topk_fraction <= 1.0:
        raise ValueError("topk_fraction must be in (0, 1].")
    weights = (
        mean_weight,
        global_worst_weight,
        topk_weight,
        per_group_worst_weight,
    )
    if any(weight < 0.0 for weight in weights):
        raise ValueError("Non-dilutable loss weights must be non-negative.")
    if not any(weight > 0.0 for weight in weights):
        raise ValueError("At least one non-dilutable loss weight must be positive.")

    spatial_error = (prediction - target).square().mean(dim=1)
    flattened_batch = spatial_error.flatten()
    flattened_groups = spatial_error.flatten(start_dim=1)
    available = torch.ones_like(spatial_error, dtype=torch.bool)
    zero = flattened_batch.new_zeros(())

    global_worst = zero
    if global_worst_weight > 0.0:
        global_index = int(flattened_batch.detach().argmax())
        global_worst = flattened_batch[global_index]
        available.flatten()[global_index] = False

    per_group_values: list[Tensor] = []
    if per_group_worst_weight > 0.0:
        for group_index, group_errors in enumerate(flattened_groups):
            group_available = available[group_index].flatten()
            candidate_indices = group_available.nonzero(as_tuple=False).flatten()
            if candidate_indices.numel() == 0:
                continue
            candidate_errors = group_errors[candidate_indices]
            selected = candidate_indices[int(candidate_errors.detach().argmax())]
            per_group_values.append(group_errors[selected])
            available[group_index].flatten()[selected] = False
    per_group_worst = (
        torch.stack(per_group_values).mean() if per_group_values else zero
    )

    topk_worst = zero
    if topk_weight > 0.0:
        remaining_indices = available.flatten().nonzero(as_tuple=False).flatten()
        if remaining_indices.numel() > 0:
            remaining_errors = flattened_batch[remaining_indices]
            topk_count = min(
                remaining_errors.numel(),
                max(1, math.ceil(flattened_batch.numel() * topk_fraction)),
            )
            topk_values, topk_positions = remaining_errors.topk(
                topk_count,
                sorted=False,
            )
            topk_worst = topk_values.mean()
            available.flatten()[remaining_indices[topk_positions]] = False

    mean_error = zero
    if mean_weight > 0.0:
        mean_values = flattened_batch[available.flatten()]
        if mean_values.numel() > 0:
            mean_error = mean_values.mean()

    return (
        mean_weight * mean_error
        + global_worst_weight * global_worst
        + topk_weight * topk_worst
        + per_group_worst_weight * per_group_worst
    )


def validate_stage_loss_weights(
    stage_loss_weights: Sequence[float],
) -> tuple[float, float, float]:
    """Validate three normalized coefficients used to fuse stage losses."""
    if len(stage_loss_weights) != 3:
        raise ValueError(
            "Exactly three stage loss weights are required; "
            f"received {len(stage_loss_weights)}."
        )
    weights = tuple(float(weight) for weight in stage_loss_weights)
    if any(not math.isfinite(weight) or weight < 0.0 for weight in weights):
        raise ValueError("Stage loss weights must be finite and non-negative.")
    if not math.isclose(sum(weights), 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(
            "Stage loss weights must sum to 1.0; "
            f"received {sum(weights):.9g}."
        )
    return weights  # type: ignore[return-value]


def logical_losses(
    teacher_maps: Sequence[Tensor],
    autoencoder_maps: Sequence[Tensor],
    r2_maps: Sequence[Tensor],
    lambda_r2: float,
    loss_topk_fraction: float,
    loss_mean_weight: float,
    loss_global_worst_weight: float,
    loss_topk_weight: float,
    loss_per_group_worst_weight: float,
    stage_loss_weights: Sequence[float] = DEFAULT_STAGE_LOSS_WEIGHTS,
) -> tuple[Tensor, Tensor, Tensor, list[Tensor], list[Tensor]]:
    assert_aligned_feature_maps(autoencoder_maps, teacher_maps, "A", "T")
    assert_aligned_feature_maps(r2_maps, autoencoder_maps, "R2", "A")

    level_a = [
        non_dilutable_reconstruction_loss(
            autoencoder_map,
            teacher_map,
            topk_fraction=loss_topk_fraction,
            mean_weight=loss_mean_weight,
            global_worst_weight=loss_global_worst_weight,
            topk_weight=loss_topk_weight,
            per_group_worst_weight=loss_per_group_worst_weight,
        )
        for autoencoder_map, teacher_map in zip(autoencoder_maps, teacher_maps)
    ]
    level_r2 = [
        non_dilutable_reconstruction_loss(
            r2_map,
            autoencoder_map.detach(),
            topk_fraction=loss_topk_fraction,
            mean_weight=loss_mean_weight,
            global_worst_weight=loss_global_worst_weight,
            topk_weight=loss_topk_weight,
            per_group_worst_weight=loss_per_group_worst_weight,
        )
        for r2_map, autoencoder_map in zip(r2_maps, autoencoder_maps)
    ]
    stage_weights = validate_stage_loss_weights(stage_loss_weights)
    weight_tensor = torch.tensor(
        stage_weights,
        device=level_a[0].device,
        dtype=level_a[0].dtype,
    )
    loss_a = (torch.stack(level_a) * weight_tensor).sum()
    loss_r2 = (torch.stack(level_r2) * weight_tensor).sum()
    total = loss_a + lambda_r2 * loss_r2
    return total, loss_a, loss_r2, level_a, level_r2


@torch.no_grad()
def logical_anomaly_map(
    autoencoder: nn.Module,
    r2: nn.Module,
    image: Tensor,
    output_size: tuple[int, int] | None = None,
    stage_normalized: bool = False,
) -> Tensor:
    """Compute and fuse raw A-R2 discrepancy maps.

    V2 stage-normalized maps reduce each native feature map with channel mean
    squared error, align only the resulting one-channel maps to stage 1, fuse
    them equally, and resize the single fused map for display. Legacy teachers
    retain their previous channel-L2 behavior.
    """
    autoencoder.eval()
    r2.eval()
    autoencoder_maps = coerce_three_feature_maps(autoencoder(image))
    r2_maps = coerce_three_feature_maps(r2(image))
    assert_aligned_feature_maps(r2_maps, autoencoder_maps, "R2", "A")

    if output_size is None:
        output_size = (int(image.shape[-2]), int(image.shape[-1]))

    maps: list[Tensor] = []
    if stage_normalized:
        fusion_size = tuple(int(value) for value in autoencoder_maps[0].shape[-2:])
        for autoencoder_map, r2_map in zip(autoencoder_maps, r2_maps):
            level_map = (autoencoder_map - r2_map).square().mean(
                dim=1,
                keepdim=True,
            )
            if level_map.shape[-2:] != fusion_size:
                level_map = F.interpolate(
                    level_map,
                    size=fusion_size,
                    mode="bilinear",
                    align_corners=False,
                )
            maps.append(level_map)
        combined_map = torch.stack(maps, dim=0).mean(dim=0)
        if combined_map.shape[-2:] != output_size:
            combined_map = F.interpolate(
                combined_map,
                size=output_size,
                mode="bilinear",
                align_corners=False,
            )
        return combined_map

    for autoencoder_map, r2_map in zip(autoencoder_maps, r2_maps):
        level_map = (autoencoder_map - r2_map).square().sum(
            dim=1,
            keepdim=True,
        ).sqrt()
        level_map = F.interpolate(
            level_map,
            size=output_size,
            mode="bilinear",
            align_corners=False,
        )
        maps.append(level_map)
    return torch.stack(maps, dim=0).mean(dim=0)


def _calibration_images(batch: Any) -> Tensor:
    if torch.is_tensor(batch):
        return batch
    if isinstance(batch, Sequence) and batch and torch.is_tensor(batch[0]):
        return batch[0]
    raise TypeError("Normal-map calibration batches must contain image tensors.")


@torch.no_grad()
def calculate_normal_map_statistics(
    autoencoder: nn.Module,
    r2: nn.Module,
    loader: DataLoader,
    device: torch.device,
    output_size: tuple[int, int] | None = None,
    max_steps: int | None = None,
    stage_normalized: bool = False,
) -> tuple[Tensor, Tensor, int]:
    """Calculate spatial population mean/std from raw normal A-R2 maps."""
    running_mean: Tensor | None = None
    running_m2: Tensor | None = None
    count = 0

    for step, batch in enumerate(loader):
        if max_steps is not None and step >= max_steps:
            break
        images = _calibration_images(batch).to(device, non_blocking=True)
        raw_maps = logical_anomaly_map(
            autoencoder,
            r2,
            images,
            output_size=output_size,
            stage_normalized=stage_normalized,
        ).double()
        if not bool(torch.isfinite(raw_maps).all()):
            raise FloatingPointError("Normal calibration produced a non-finite anomaly map.")

        batch_count = int(raw_maps.shape[0])
        batch_mean = raw_maps.mean(dim=0, keepdim=True)
        batch_m2 = (raw_maps - batch_mean).square().sum(dim=0, keepdim=True)
        if running_mean is None:
            running_mean = batch_mean
            running_m2 = batch_m2
            count = batch_count
            continue

        assert running_m2 is not None
        combined_count = count + batch_count
        delta = batch_mean - running_mean
        running_mean = running_mean + delta * (batch_count / combined_count)
        running_m2 = (
            running_m2
            + batch_m2
            + delta.square() * (count * batch_count / combined_count)
        )
        count = combined_count

    if running_mean is None or running_m2 is None or count == 0:
        raise RuntimeError("Normal-map calibration loader produced no images.")

    population_std = (running_m2 / count).clamp_min(0.0).sqrt()
    return running_mean.float(), population_std.float(), count


def standardize_anomaly_map(
    anomaly_map: Tensor,
    normal_mean: Tensor,
    normal_std: Tensor,
    eps: float = 1e-8,
) -> Tensor:
    """Apply one checkpoint-owned spatial normal ruler to raw anomaly maps."""
    if anomaly_map.ndim != 4 or anomaly_map.shape[1] != 1:
        raise ValueError(
            "Anomaly maps must have shape [B, 1, H, W]; "
            f"received {tuple(anomaly_map.shape)}."
        )
    expected_shape = (1, 1, int(anomaly_map.shape[-2]), int(anomaly_map.shape[-1]))
    if tuple(normal_mean.shape) != expected_shape or tuple(normal_std.shape) != expected_shape:
        raise ValueError(
            "Normal mean/std must have shape "
            f"{expected_shape}; received {tuple(normal_mean.shape)} and "
            f"{tuple(normal_std.shape)}."
        )
    if eps <= 0.0:
        raise ValueError("Standardization epsilon must be positive.")
    if not bool(torch.isfinite(normal_mean).all()) or not bool(torch.isfinite(normal_std).all()):
        raise ValueError("Normal mean/std must contain only finite values.")
    if bool((normal_std < 0).any()):
        raise ValueError("Normal standard deviation must be non-negative.")
    standardized = (anomaly_map - normal_mean) / (normal_std + eps)
    return torch.nan_to_num(standardized, nan=0.0, posinf=0.0, neginf=0.0)


def standardized_map_for_display(z_map: Tensor, display_max: float = 6.0) -> Tensor:
    """Map positive z-scores to one fixed [0, 1] visualization range."""
    if z_map.ndim != 4 or z_map.shape[1] != 1:
        raise ValueError(
            "Standardized maps must have shape [B, 1, H, W]; "
            f"received {tuple(z_map.shape)}."
        )
    if not math.isfinite(display_max) or display_max <= 0.0:
        raise ValueError("Visualization z-score maximum must be positive and finite.")
    return (torch.relu(z_map) / display_max).clamp(0.0, 1.0)


def normal_statistics_from_checkpoint(
    checkpoint: Mapping[str, Any],
    expected_size: tuple[int, int],
    device: torch.device,
) -> tuple[Tensor, Tensor, int, float]:
    """Load and strictly validate spatial normal-map checkpoint calibration."""
    required = (
        NORMAL_MAP_MEAN_KEY,
        NORMAL_MAP_STD_KEY,
        NORMAL_MAP_COUNT_KEY,
        VISUALIZATION_Z_MAX_KEY,
    )
    missing = [key for key in required if key not in checkpoint]
    if missing:
        raise KeyError(
            "Checkpoint is missing normal-map calibration fields: "
            + ", ".join(missing)
        )

    normal_mean = checkpoint[NORMAL_MAP_MEAN_KEY]
    normal_std = checkpoint[NORMAL_MAP_STD_KEY]
    if not torch.is_tensor(normal_mean) or not torch.is_tensor(normal_std):
        raise TypeError("Checkpoint normal-map calibration mean/std must be tensors.")
    normal_mean = normal_mean.detach().float().to(device)
    normal_std = normal_std.detach().float().to(device)
    expected_shape = (1, 1, int(expected_size[0]), int(expected_size[1]))
    if tuple(normal_mean.shape) != expected_shape or tuple(normal_std.shape) != expected_shape:
        raise ValueError(
            "Checkpoint normal-map calibration has incompatible shape: expected "
            f"{expected_shape}, received {tuple(normal_mean.shape)} and "
            f"{tuple(normal_std.shape)}."
        )
    if not bool(torch.isfinite(normal_mean).all()) or not bool(torch.isfinite(normal_std).all()):
        raise ValueError("Checkpoint normal-map calibration must be finite.")
    if bool((normal_std < 0).any()):
        raise ValueError("Checkpoint normal-map standard deviation must be non-negative.")

    count = int(checkpoint[NORMAL_MAP_COUNT_KEY])
    if count <= 0:
        raise ValueError("Checkpoint normal-map calibration count must be positive.")
    display_max = float(checkpoint[VISUALIZATION_Z_MAX_KEY])
    if not math.isfinite(display_max) or display_max <= 0.0:
        raise ValueError("Checkpoint visualization z-score maximum must be positive and finite.")
    return normal_mean, normal_std, count, display_max


def write_normal_statistics_to_checkpoint(
    checkpoint_path: Path,
    *,
    normal_mean: Tensor,
    normal_std: Tensor,
    count: int,
    display_max: float,
) -> None:
    """Atomically attach validated spatial calibration to a checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError("Training checkpoint must contain a mutable mapping.")
    calibration = {
        NORMAL_MAP_MEAN_KEY: normal_mean.detach().float().cpu(),
        NORMAL_MAP_STD_KEY: normal_std.detach().float().cpu(),
        NORMAL_MAP_COUNT_KEY: int(count),
        VISUALIZATION_Z_MAX_KEY: float(display_max),
    }
    normal_statistics_from_checkpoint(
        calibration,
        expected_size=(int(normal_mean.shape[-2]), int(normal_mean.shape[-1])),
        device=torch.device("cpu"),
    )
    checkpoint.update(calibration)

    temporary_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
    try:
        torch.save(checkpoint, temporary_path)
        os.replace(temporary_path, checkpoint_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def should_visualize(epoch_number: int, vis_every: int) -> bool:
    """Return whether a one-based epoch is a requested visualization interval."""
    if epoch_number <= 0:
        raise ValueError("Visualization epoch numbers must be positive.")
    if vis_every < 0:
        raise ValueError("Visualization interval must be non-negative.")
    return vis_every > 0 and epoch_number % vis_every == 0


def colorize_anomaly_map(normalized_map: Tensor) -> Tensor:
    """Convert [0, 1] maps to RGB cold-to-hot color maps."""
    if normalized_map.ndim != 4 or normalized_map.shape[1] != 1:
        raise ValueError(
            "Normalized maps must have shape [B, 1, H, W]; "
            f"received {tuple(normalized_map.shape)}."
        )
    values = normalized_map.clamp(0.0, 1.0)
    red = (1.5 - (4.0 * values - 3.0).abs()).clamp(0.0, 1.0)
    green = (1.5 - (4.0 * values - 2.0).abs()).clamp(0.0, 1.0)
    blue = (1.5 - (4.0 * values - 1.0).abs()).clamp(0.0, 1.0)
    return torch.cat((red, green, blue), dim=1)


def denormalize_image(image: Tensor) -> Tensor:
    """Undo ImageNet normalization for validation-image overlays."""
    mean = torch.tensor(IMAGENET_MEAN, device=image.device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=image.device).view(3, 1, 1)
    return (image * std + mean).clamp(0.0, 1.0)


def tensor_sha256(tensor: Tensor) -> str:
    """Return a stable identity for the fixed validation visualization tensor."""
    array = tensor.detach().float().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def save_validation_visualization(
    output_dir: Path,
    epoch: int,
    display_map: Tensor,
    raw_map: Tensor,
    z_map: Tensor,
    image: Tensor,
    normal_mean: Tensor,
    normal_std: Tensor,
    calibration_count: int,
    validation_evaluated_count: int,
    validation_population_count: int,
    display_max: float,
    validation_image_id: str,
    overlay_alpha: float = 0.6,
) -> None:
    """Save a calibrated validation heat map, overlay, and ruler metadata."""
    display_map = display_map.detach().float().cpu()
    raw_map = raw_map.detach().float().cpu()
    z_map = z_map.detach().float().cpu()
    normal_mean = normal_mean.detach().float().cpu()
    normal_std = normal_std.detach().float().cpu()
    image = image.detach().float().cpu()
    color_map = colorize_anomaly_map(display_map.unsqueeze(0))[0]
    overlay = (
        overlay_alpha * denormalize_image(image)
        + (1.0 - overlay_alpha) * color_map
    ).clamp(0.0, 1.0)

    heat_map_dir = output_dir / "heat_maps"
    heat_map_dir.mkdir(parents=True, exist_ok=True)
    heat_map_path = heat_map_dir / f"epoch_{epoch:03d}_heatmap.png"
    overlay_path = heat_map_dir / f"epoch_{epoch:03d}_overlay.png"
    metadata_path = heat_map_dir / f"epoch_{epoch:03d}_calibration.json"
    heat_map_image = color_map.mul(255).byte().permute(1, 2, 0).numpy()
    overlay_image = overlay.mul(255).byte().permute(1, 2, 0).numpy()
    Image.fromarray(heat_map_image, mode="RGB").save(heat_map_path)
    Image.fromarray(overlay_image, mode="RGB").save(overlay_path)
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "epoch": epoch,
                "normalization": "spatial normal-training z-score",
                "normal_images": calibration_count,
                "validation_images_evaluated": validation_evaluated_count,
                "validation_population_images": validation_population_count,
                "validation_images_visualized": 1,
                "normal_mean_min": float(normal_mean.min()),
                "normal_mean_max": float(normal_mean.max()),
                "normal_mean_average": float(normal_mean.mean()),
                "normal_std_min": float(normal_std.min()),
                "normal_std_max": float(normal_std.max()),
                "normal_std_average": float(normal_std.mean()),
                "validation_raw_min": float(raw_map.min()),
                "validation_raw_max": float(raw_map.max()),
                "validation_z_min": float(z_map.min()),
                "validation_z_max": float(z_map.max()),
                "display_z_min": 0.0,
                "display_z_max": display_max,
                "validation_image_id": validation_image_id,
            },
            handle,
            indent=2,
        )


def autocast_context(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def run_epoch(
    *,
    teacher: FrozenTeacherAdapter,
    autoencoder: AsymmetricLogicalAutoencoder,
    r2: LogicalReconstructionNetR2V5,
    loader: DataLoader[Tensor],
    device: torch.device,
    lambda_r2: float,
    loss_topk_fraction: float,
    loss_mean_weight: float,
    loss_global_worst_weight: float,
    loss_topk_weight: float,
    loss_per_group_worst_weight: float,
    stage_loss_weights: Sequence[float],
    slot_loss_fn: SlotAttentionLoss | None,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler | None,
    amp: bool,
    max_steps: int | None = None,
    description: str,
) -> EpochMetrics:
    training = optimizer is not None
    teacher.eval()
    autoencoder.train(training)
    r2.train(training)

    total_loss = 0.0
    total_loss_a = 0.0
    total_loss_r2 = 0.0
    total_slot_loss = 0.0
    slot_term_sums = {
        "feature_prediction": 0.0,
        "object_diversity": 0.0,
        "object_overlap": 0.0,
        "object_consistency": 0.0,
        "object_commitment": 0.0,
        "mask_consistency": 0.0,
        "smoothness": 0.0,
        "dead_slot": 0.0,
    }
    level_a_sums = [0.0, 0.0, 0.0]
    level_r2_sums = [0.0, 0.0, 0.0]
    batches = 0
    samples = 0

    progress = tqdm(loader, desc=description, leave=False)
    for step, batch in enumerate(progress):
        if max_steps is not None and step >= max_steps:
            break
        if isinstance(batch, (tuple, list)):
            if len(batch) != 2:
                raise ValueError("Paired Slot Attention batches must contain exactly two views.")
            view1, view2 = batch
        else:
            # Smoke tests and programmatic callers may still provide one view.
            # Reusing it is geometrically valid and disables only appearance
            # variation, not the two-view loss path.
            view1 = batch
            view2 = batch
        if not isinstance(view1, Tensor) or not isinstance(view2, Tensor):
            raise TypeError("Training batches must contain image tensors.")
        view1 = view1.to(device, non_blocking=True)
        view2 = view2.to(device, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.no_grad():
            teacher_maps = teacher(view1)

        grad_context = torch.enable_grad() if training else torch.no_grad()
        with grad_context, autocast_context(device, amp):
            autoencoder_maps, slot_output_1 = autoencoder.forward_with_slot_output(view1)
            r2_maps = r2(view1)
            logical_loss, loss_a, loss_r2, level_a, level_r2 = logical_losses(
                teacher_maps=teacher_maps,
                autoencoder_maps=autoencoder_maps,
                r2_maps=r2_maps,
                lambda_r2=lambda_r2,
                loss_topk_fraction=loss_topk_fraction,
                loss_mean_weight=loss_mean_weight,
                loss_global_worst_weight=loss_global_worst_weight,
                loss_topk_weight=loss_topk_weight,
                loss_per_group_worst_weight=loss_per_group_worst_weight,
                stage_loss_weights=stage_loss_weights,
            )
            if slot_output_1 is None:
                slot_terms = {
                    name: logical_loss.new_zeros(())
                    for name in slot_term_sums
                }
                slot_loss = logical_loss.new_zeros(())
            else:
                _, slot_output_2 = autoencoder.forward_with_slot_output(view2)
                if slot_output_2 is None:
                    raise RuntimeError("The second Slot Attention view did not produce slot outputs.")
                active_slot_loss = slot_loss_fn or SlotAttentionLoss()
                slot_terms = active_slot_loss.components(slot_output_1, slot_output_2)
                slot_loss = slot_terms["total"]
            loss = logical_loss + slot_loss

        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss encountered: {float(loss.detach())}")

        if training:
            if scaler is not None and scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    list(autoencoder.parameters()) + list(r2.parameters()),
                    max_norm=10.0,
                )
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(autoencoder.parameters()) + list(r2.parameters()),
                    max_norm=10.0,
                )
                optimizer.step()

        total_loss += float(loss.detach())
        total_loss_a += float(loss_a.detach())
        total_loss_r2 += float(loss_r2.detach())
        total_slot_loss += float(slot_loss.detach())
        for name in slot_term_sums:
            slot_term_sums[name] += float(slot_terms[name].detach())
        for index in range(3):
            level_a_sums[index] += float(level_a[index].detach())
            level_r2_sums[index] += float(level_r2[index].detach())
        batches += 1
        samples += int(view1.shape[0])

        progress.set_postfix(
            loss=f"{float(loss.detach()):.4f}",
            A=f"{float(loss_a.detach()):.4f}",
            R2=f"{float(loss_r2.detach()):.4f}",
            Slot=f"{float(slot_loss.detach()):.4f}",
        )

    if batches == 0:
        raise RuntimeError("The data loader produced no batches.")

    return EpochMetrics(
        loss=total_loss / batches,
        loss_a=total_loss_a / batches,
        loss_r2=total_loss_r2 / batches,
        slot_loss=total_slot_loss / batches,
        slot_terms={name: value / batches for name, value in slot_term_sums.items()},
        level_a=[value / batches for value in level_a_sums],
        level_r2=[value / batches for value in level_r2_sums],
        batches=batches,
        samples=samples,
    )


def build_slot_attention_loss(
    args: argparse.Namespace,
    device: torch.device,
) -> SlotAttentionLoss:
    """Create the configured two-view Slot Attention objective."""
    return SlotAttentionLoss(
        feature_prediction_weight=args.slot_feature_prediction_weight,
        object_diversity_weight=args.slot_object_diversity_weight,
        object_overlap_weight=args.slot_object_overlap_weight,
        object_consistency_weight=args.slot_object_consistency_weight,
        object_commitment_weight=args.slot_object_commitment_weight,
        mask_consistency_weight=args.slot_mask_consistency_weight,
        smoothness_weight=args.slot_smoothness_weight,
        dead_slot_weight=args.slot_dead_slot_weight,
        minimum_mass=args.slot_minimum_mass,
    ).to(device)


def contextual_r2_head_loss(
    r2_maps: Sequence[Tensor],
    autoencoder_maps: Sequence[Tensor],
) -> tuple[Tensor, list[Tensor]]:
    """Equal-stage plain MSE used only by terminal contextual-head fitting."""
    assert_aligned_feature_maps(r2_maps, autoencoder_maps, "R2", "A")
    stage_losses = [
        (r2_map - autoencoder_map.detach()).square().mean()
        for r2_map, autoencoder_map in zip(r2_maps, autoencoder_maps)
    ]
    return torch.stack(stage_losses).mean(), stage_losses


def primary_image_view(batch: Tensor | tuple[Tensor, Tensor] | list[Tensor]) -> Tensor:
    """Select the reconstruction view from either single or paired batches."""
    if isinstance(batch, (tuple, list)):
        if len(batch) != 2:
            raise ValueError("Paired image batches must contain exactly two views.")
        batch = batch[0]
    if not isinstance(batch, Tensor):
        raise TypeError("Expected an image tensor or an image-view pair.")
    return batch


@torch.no_grad()
def evaluate_contextual_r2_heads(
    *,
    autoencoder: nn.Module,
    r2: LogicalReconstructionNetR2V5,
    loader: DataLoader[Tensor],
    device: torch.device,
    amp: bool,
) -> dict[str, Any]:
    """Evaluate every held-out image with the terminal head objective."""
    autoencoder.eval()
    r2.eval()
    loss_sum = 0.0
    stage_sums = [0.0, 0.0, 0.0]
    batches = 0
    images_evaluated = 0
    for batch in loader:
        images = primary_image_view(batch)
        images = images.to(device, non_blocking=True)
        with autocast_context(device, amp):
            autoencoder_maps = autoencoder(images)
            r2_maps = r2(images)
            loss, stage_losses = contextual_r2_head_loss(
                r2_maps,
                autoencoder_maps,
            )
        loss_sum += float(loss)
        for index, stage_loss in enumerate(stage_losses):
            stage_sums[index] += float(stage_loss)
        batches += 1
        images_evaluated += int(images.shape[0])
    if batches == 0:
        raise RuntimeError("The contextual-head validation loader produced no batches.")
    return {
        "validation_loss": loss_sum / batches,
        "validation_stage_mse": [value / batches for value in stage_sums],
        "validation_batches": batches,
        "validation_images": images_evaluated,
    }


def calibrate_contextual_r2_heads(
    *,
    autoencoder: nn.Module,
    r2: LogicalReconstructionNetR2V5,
    train_loader: DataLoader[Tensor],
    validation_loader: DataLoader[Tensor],
    device: torch.device,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    amp: bool,
) -> list[dict[str, Any]]:
    """Fit only contextual R2 heads on clean normal images with plain MSE."""
    if epochs < 1:
        raise ValueError("Contextual R2 head calibration epochs must be positive.")
    if not isinstance(r2, LogicalReconstructionNetR2V5) or not all(
        isinstance(head, ContextualResidualR2Head) for head in r2.heads
    ):
        raise TypeError(
            "Contextual head calibration requires LogicalReconstructionNetR2V5 "
            "with ContextualResidualR2Head outputs."
        )

    for parameter in autoencoder.parameters():
        parameter.requires_grad_(False)
    for parameter in r2.parameters():
        parameter.requires_grad_(False)
    for parameter in r2.heads.parameters():
        parameter.requires_grad_(True)
    autoencoder.eval()
    r2.eval()

    head_parameters = list(r2.heads.parameters())
    optimizer = torch.optim.Adam(
        head_parameters,
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=amp and device.type == "cuda",
    )
    history: list[dict[str, Any]] = [
        {
            "epoch": 0,
            "objective": "equal_stage_plain_mean_mse",
            "train_loss": None,
            **evaluate_contextual_r2_heads(
                autoencoder=autoencoder,
                r2=r2,
                loader=validation_loader,
                device=device,
                amp=amp,
            ),
        }
    ]

    for epoch in range(1, epochs + 1):
        train_loss_sum = 0.0
        train_batches = 0
        train_images = 0
        progress = tqdm(
            train_loader,
            desc=f"R2 contextual heads {epoch}/{epochs}",
            leave=False,
        )
        for images in progress:
            images = images.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                autoencoder_maps = autoencoder(images)
            with autocast_context(device, amp):
                r2_maps = r2(images)
                loss, _ = contextual_r2_head_loss(r2_maps, autoencoder_maps)
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    "Non-finite contextual R2 head loss encountered: "
                    f"{float(loss.detach())}"
                )
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(head_parameters, max_norm=10.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head_parameters, max_norm=10.0)
                optimizer.step()
            train_loss_sum += float(loss.detach())
            train_batches += 1
            train_images += int(images.shape[0])
            progress.set_postfix(loss=f"{float(loss.detach()):.4f}")
        if train_batches == 0:
            raise RuntimeError("The contextual-head training loader produced no batches.")

        row = {
            "epoch": epoch,
            "objective": "equal_stage_plain_mean_mse",
            "train_loss": train_loss_sum / train_batches,
            "train_batches": train_batches,
            "train_images": train_images,
            **evaluate_contextual_r2_heads(
                autoencoder=autoencoder,
                r2=r2,
                loader=validation_loader,
                device=device,
                amp=amp,
            ),
        }
        history.append(row)
        print(
            f"R2 contextual head epoch {epoch:03d}/{epochs:03d}: "
            f"train={row['train_loss']:.6f}, "
            f"valid={row['validation_loss']:.6f}"
        )
    return history


def save_checkpoint(
    path: Path,
    *,
    epoch: int,
    autoencoder: AsymmetricLogicalAutoencoder,
    r2: LogicalReconstructionNetR2V5,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    specs: Sequence[FeatureSpec],
    args: argparse.Namespace,
    best_metric: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "epoch": epoch,
        "autoencoder": autoencoder.state_dict(),
        "r2": r2.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "feature_specs": [asdict(spec) for spec in specs],
        "best_metric": best_metric,
        "loss_objective": LOSS_OBJECTIVE,
        "autoencoder_architecture": autoencoder.architecture,
        "r2_head_architecture": (
            CONTEXTUAL_R2_HEAD_ARCHITECTURE
            if isinstance(r2, LogicalReconstructionNetR2V5)
            else "legacy_multireceptive_1x1"
        ),
        "configuration": vars(args),
    }
    torch.save(checkpoint, path)


def file_sha256(path: Path) -> str:
    """Return a stable SHA-256 digest for checkpoint preservation checks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_contextual_r2_checkpoint(
    *,
    source_path: Path,
    output_path: Path,
    r2: LogicalReconstructionNetR2V5,
    history: Sequence[Mapping[str, Any]],
) -> None:
    """Write a separate inference checkpoint with calibrated contextual heads."""
    if not history:
        raise ValueError("Contextual R2 checkpoint history must not be empty.")
    source_hash = file_sha256(source_path)
    checkpoint = torch.load(source_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, Mapping):
        raise TypeError("The source checkpoint must contain a mapping.")
    calibrated = dict(checkpoint)
    calibrated["r2"] = {
        key: value.detach().cpu() for key, value in r2.state_dict().items()
    }
    calibrated.pop("optimizer", None)
    calibrated.pop("scaler", None)
    calibrated["checkpoint_role"] = "inference_contextual_r2_heads"
    calibrated["r2_head_architecture"] = CONTEXTUAL_R2_HEAD_ARCHITECTURE
    calibrated["r2_head_calibration"] = {
        "epochs": int(history[-1]["epoch"]),
        "objective": "equal_stage_plain_mean_mse",
        "augmentation": "none",
        "frozen": ["autoencoder", "r2.encoder"],
        "source_checkpoint": str(source_path.resolve()),
        "source_checkpoint_sha256": source_hash,
        "history": [dict(row) for row in history],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(calibrated, output_path)
    if file_sha256(source_path) != source_hash:
        raise RuntimeError("The source checkpoint changed during contextual calibration.")


def migrate_grouped_decoder_state_dict(
    state_dict: Mapping[str, Tensor],
    expected_state_dict: Mapping[str, Tensor],
) -> tuple[dict[str, Tensor], tuple[str, ...]]:
    """Expand legacy grouped decoder kernels into dense block-diagonal kernels.

    A grouped ``ConvTranspose2d`` stores weights as
    ``[in_channels, out_channels / groups, kH, kW]``. The dense equivalent is
    initialized to zero and receives each legacy group in its corresponding
    input/output block. This preserves every existing connection while making
    all previously absent cross-group connections trainable.

    Only decoder transpose-convolution weights with a compatible grouped-to-
    dense shape are migrated. Every other key is left unchanged so strict
    ``load_state_dict`` validation still exposes unrelated incompatibilities.
    """
    migrated = dict(state_dict)
    migrated_keys: list[str] = []
    for key, expected in expected_state_dict.items():
        source = state_dict.get(key)
        if source is None or source.shape == expected.shape:
            continue
        if not (
            key.startswith("decoders.")
            and key.endswith(".weight")
            and source.ndim == 4
            and expected.ndim == 4
            and source.shape[0] == expected.shape[0]
            and source.shape[2:] == expected.shape[2:]
            and expected.shape[1] > source.shape[1]
            and expected.shape[1] % source.shape[1] == 0
        ):
            continue

        groups = expected.shape[1] // source.shape[1]
        if groups <= 1 or source.shape[0] % groups != 0:
            continue
        input_channels_per_group = source.shape[0] // groups
        output_channels_per_group = source.shape[1]
        expanded = torch.zeros_like(expected, device=source.device)
        for group in range(groups):
            input_start = group * input_channels_per_group
            output_start = group * output_channels_per_group
            expanded[
                input_start : input_start + input_channels_per_group,
                output_start : output_start + output_channels_per_group,
            ].copy_(source[input_start : input_start + input_channels_per_group])
        migrated[key] = expanded
        migrated_keys.append(key)

    return migrated, tuple(migrated_keys)


def load_autoencoder_checkpoint_state(
    autoencoder: AsymmetricLogicalAutoencoder,
    state_dict: Mapping[str, Tensor],
) -> tuple[str, ...]:
    """Load A state, migrating compatible legacy grouped decoder kernels."""
    migrated_state, migrated_keys = migrate_grouped_decoder_state_dict(
        state_dict,
        autoencoder.state_dict(),
    )
    autoencoder.load_state_dict(migrated_state)
    return migrated_keys


def migrate_contextual_r2_head_state_dict(
    state_dict: Mapping[str, Tensor],
    expected_state_dict: Mapping[str, Tensor],
) -> tuple[dict[str, Tensor], tuple[str, ...]]:
    """Move legacy linear R2V5 heads into zero-residual contextual heads.

    Legacy heads store ``heads.N.weight`` and ``heads.N.bias``. Contextual
    heads store the same projection under ``heads.N.projection`` and add a
    zero-initialized ``heads.N.correction.weight``. Only this exact key-layout
    transition is accepted; strict ``load_state_dict`` validation remains
    responsible for every unrelated missing key or shape mismatch.
    """
    migrated = dict(state_dict)
    migrated_keys: list[str] = []
    contextual_indices = sorted(
        {
            key.split(".")[1]
            for key in expected_state_dict
            if key.startswith("heads.") and ".projection." in key
        }
    )
    for index in contextual_indices:
        correction_key = f"heads.{index}.correction.weight"
        moved_projection = False
        for parameter_name in ("weight", "bias"):
            legacy_key = f"heads.{index}.{parameter_name}"
            projection_key = f"heads.{index}.projection.{parameter_name}"
            if legacy_key not in migrated or projection_key in migrated:
                continue
            migrated[projection_key] = migrated.pop(legacy_key)
            migrated_keys.append(legacy_key)
            moved_projection = True
        if moved_projection and correction_key not in migrated:
            migrated[correction_key] = torch.zeros_like(
                expected_state_dict[correction_key]
            )
    return migrated, tuple(migrated_keys)


def load_r2_checkpoint_state(
    r2: nn.Module,
    state_dict: Mapping[str, Tensor],
) -> tuple[str, ...]:
    """Strictly load R2, migrating only legacy linear V5 output heads."""
    migrated_state, migrated_keys = migrate_contextual_r2_head_state_dict(
        state_dict,
        r2.state_dict(),
    )
    r2.load_state_dict(migrated_state)
    return migrated_keys


def load_training_checkpoint(
    path: Path,
    *,
    autoencoder: AsymmetricLogicalAutoencoder,
    r2: LogicalReconstructionNetR2V5,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    specs: Sequence[FeatureSpec],
    loss_topk_fraction: float,
    loss_mean_weight: float,
    loss_global_worst_weight: float,
    loss_topk_weight: float,
    loss_per_group_worst_weight: float,
    stage_loss_weights: Sequence[float] = DEFAULT_STAGE_LOSS_WEIGHTS,
) -> tuple[int, float]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    saved_autoencoder_architecture = checkpoint.get(
        "autoencoder_architecture",
        GLOBAL_LATENT_AUTOENCODER_ARCHITECTURE,
    )
    if saved_autoencoder_architecture != autoencoder.architecture:
        raise ValueError(
            "Checkpoint autoencoder architecture does not match the current "
            f"model: {saved_autoencoder_architecture!r} != "
            f"{autoencoder.architecture!r}."
        )
    saved_loss_objective = checkpoint.get("loss_objective")
    if saved_loss_objective not in {
        LOSS_OBJECTIVE,
        LEGACY_OVERLAPPING_LOSS_OBJECTIVE,
    }:
        raise ValueError(
            "Checkpoint loss objective is incompatible with the current "
            f"{LOSS_OBJECTIVE!r} objective and supported migration from "
            f"{LEGACY_OVERLAPPING_LOSS_OBJECTIVE!r}; received "
            f"{saved_loss_objective!r}."
        )
    saved_configuration = checkpoint.get("configuration", {})
    saved_topk_fraction = saved_configuration.get("loss_topk_fraction")
    if saved_topk_fraction is None or not math.isclose(
        float(saved_topk_fraction),
        loss_topk_fraction,
    ):
        raise ValueError(
            "Checkpoint loss_topk_fraction does not match the current run: "
            f"{saved_topk_fraction!r} != {loss_topk_fraction!r}."
        )
    expected_weights = {
        "loss_mean_weight": loss_mean_weight,
        "loss_global_worst_weight": loss_global_worst_weight,
        "loss_topk_weight": loss_topk_weight,
        "loss_per_group_worst_weight": loss_per_group_worst_weight,
    }
    for name, expected in expected_weights.items():
        saved = saved_configuration.get(name)
        if saved is None or not math.isclose(float(saved), expected):
            raise ValueError(
                f"Checkpoint {name} does not match the current run: "
                f"{saved!r} != {expected!r}."
            )
    expected_stage_weights = validate_stage_loss_weights(stage_loss_weights)
    saved_stage_weights = saved_configuration.get("stage_loss_weights")
    if saved_stage_weights is None:
        raise ValueError("Checkpoint does not define stage_loss_weights.")
    validated_saved_stage_weights = validate_stage_loss_weights(saved_stage_weights)
    if any(
        not math.isclose(saved, expected, rel_tol=0.0, abs_tol=1e-9)
        for saved, expected in zip(
            validated_saved_stage_weights,
            expected_stage_weights,
        )
    ):
        raise ValueError(
            "Checkpoint stage_loss_weights do not match the current run: "
            f"{validated_saved_stage_weights!r} != {expected_stage_weights!r}."
        )
    saved_specs = tuple(FeatureSpec(**item) for item in checkpoint["feature_specs"])
    if tuple(specs) != saved_specs:
        raise ValueError(
            f"Checkpoint feature specs {saved_specs} do not match current teacher specs {tuple(specs)}."
        )
    migrated_keys = load_autoencoder_checkpoint_state(
        autoencoder,
        checkpoint["autoencoder"],
    )
    migrated_r2_keys = load_r2_checkpoint_state(r2, checkpoint["r2"])
    objective_migrated = saved_loss_objective == LEGACY_OVERLAPPING_LOSS_OBJECTIVE
    if migrated_keys or migrated_r2_keys or objective_migrated:
        reasons: list[str] = []
        if migrated_keys:
            reasons.append(
                f"expanded {len(migrated_keys)} grouped decoder kernel(s) to dense"
            )
        if objective_migrated:
            reasons.append("changed overlapping hard-loss membership to exclusive")
        if migrated_r2_keys:
            reasons.append(
                "moved three linear R2 projections into zero-residual "
                "contextual heads"
            )
        print(
            "Migrated training checkpoint: "
            + "; ".join(reasons)
            + ". Adam state, AMP scaler state, and the incomparable best metric "
            "were reset."
        )
        return int(checkpoint["epoch"]) + 1, math.inf

    optimizer.load_state_dict(checkpoint["optimizer"])
    if "scaler" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler"])
    return int(checkpoint["epoch"]) + 1, float(checkpoint.get("best_metric", math.inf))


@torch.no_grad()
def calibrate_saved_checkpoint(
    checkpoint_path: Path,
    *,
    autoencoder: AsymmetricLogicalAutoencoder,
    r2: LogicalReconstructionNetR2V5,
    loader: DataLoader,
    device: torch.device,
    display_max: float,
) -> tuple[Tensor, Tensor, int]:
    """Calculate and attach calibration matching one saved A/R2 checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, Mapping):
        raise TypeError("Training checkpoint must contain a mapping.")
    try:
        load_autoencoder_checkpoint_state(autoencoder, checkpoint["autoencoder"])
        load_r2_checkpoint_state(r2, checkpoint["r2"])
    except KeyError as error:
        raise KeyError("Checkpoint must contain autoencoder and r2 states.") from error
    configuration = checkpoint.get("configuration", {})
    if isinstance(configuration, argparse.Namespace):
        configuration = vars(configuration)
    stage_normalized = (
        isinstance(configuration, Mapping)
        and configuration.get("teacher_arch") == "ResNet-18V2"
    )
    normal_mean, normal_std, count = calculate_normal_map_statistics(
        autoencoder,
        r2,
        loader,
        device=device,
        stage_normalized=stage_normalized,
    )
    write_normal_statistics_to_checkpoint(
        checkpoint_path,
        normal_mean=normal_mean,
        normal_std=normal_std,
        count=count,
        display_max=display_max,
    )
    return normal_mean, normal_std, count


def write_metrics_row(csv_path: Path, row: Mapping[str, Any]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    exists = csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def infer_teacher_specs(
    teacher: FrozenTeacherAdapter,
    image_size: int,
    device: torch.device,
) -> tuple[FeatureSpec, FeatureSpec, FeatureSpec]:
    teacher.eval()
    dummy = torch.zeros(1, 3, image_size, image_size, device=device)
    with torch.no_grad():
        outputs = teacher(dummy)
    specs = feature_specs(outputs)
    for index, spec in enumerate(specs, start=1):
        if spec.height <= 0 or spec.width <= 0 or spec.channels <= 0:
            raise ValueError(f"Invalid teacher feature spec at level {index}: {spec}")
    return specs


def create_logical_models(
    args: argparse.Namespace,
    specs: Sequence[FeatureSpec],
    device: torch.device,
) -> tuple[
    AsymmetricLogicalAutoencoder,
    LogicalReconstructionNetR2 | LogicalReconstructionNetR2V5,
]:
    autoencoder = AsymmetricLogicalAutoencoder(
        image_size=args.image_size,
        output_specs=specs,
        latent_dim=args.latent_dim,
        encoder_base_channels=args.a_base_channels,
        decoder_base_channels=args.a_base_channels,
        max_channels=args.a_max_channels,
        architecture=getattr(
            args,
            "autoencoder_architecture",
            GLOBAL_LATENT_AUTOENCODER_ARCHITECTURE,
        ),
    ).to(device)
    native_v2_sizes = (
        (args.image_size // 8, args.image_size // 8),
        (args.image_size // 16, args.image_size // 16),
        (args.image_size // 32, args.image_size // 32),
    )
    uses_native_v2_layout = tuple(
        (spec.height, spec.width) for spec in specs
    ) == native_v2_sizes
    if uses_native_v2_layout:
        r2 = LogicalReconstructionNetR2V5(
            image_size=args.image_size,
            output_specs=specs,
        ).to(device)
    else:
        r2 = LogicalReconstructionNetR2(
            image_size=args.image_size,
            output_specs=specs,
            hidden_channels=args.r2_width,
        ).to(device)
    return autoencoder, r2


@torch.no_grad()
def inspect_normalized_batch(
    teacher: FrozenMuDeNetTeacherV2,
    images: Tensor,
) -> None:
    teacher.eval()

    t1, t2, t3 = teacher(images)

    for name, descriptor in zip(
        ("T1", "T2", "T3"),
        (t1, t2, t3),
    ):
        channel_means = descriptor.mean(
            dim=(0, 2, 3)
        )

        channel_stds = descriptor.std(
            dim=(0, 2, 3),
            unbiased=False,
        )

        print(
            f"{name}: "
            f"average channel mean="
            f"{channel_means.mean().item():.4f}, "
            f"average channel std="
            f"{channel_stds.mean().item():.4f}"
        )

def train(args: argparse.Namespace) -> None:
    validate_image_size(args.image_size)
    seed_everything(args.seed, args.deterministic)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "configuration.json").open("w", encoding="utf-8") as handle:
        json.dump(vars(args), handle, indent=2, default=str)

    train_loader, validation_loader = build_loaders(args)
    calibration_loader = build_normal_calibration_loader(args)
    validation_visual_image: Tensor | None = None
    validation_visual_image_id: str | None = None
    if validation_loader is not None and args.vis_every > 0:
        # validation_loader is not shuffled, so this permanently selects the
        # first held-out validation image for all visualization epochs.
        validation_batch = next(iter(validation_loader))
        validation_view = validation_batch[0] if isinstance(validation_batch, (tuple, list)) else validation_batch
        validation_visual_image = validation_view[:1].to(
            device,
            non_blocking=True,
        )
        validation_visual_image_id = tensor_sha256(validation_visual_image[0])
    teacher = load_frozen_teacher(args, device)
    specs = infer_teacher_specs(teacher, args.image_size, device)
    stage_normalized_v2 = args.teacher_arch == "ResNet-18V2"

    if stage_normalized_v2:
        statistics_ready = calibrate_teacher_statistics(
            teacher=teacher,
            data_loader=calibration_loader,
            device=device,
            maximum_batches=None,
        )
        print(f"Calibrated teacher statistics: {statistics_ready}")
        inspect_normalized_batch(
            teacher,
            next(iter(calibration_loader)).to(device, non_blocking=True),
        )

    autoencoder, r2 = create_logical_models(args, specs, device)
    slot_loss_fn = build_slot_attention_loss(args, device)

    optimizer = torch.optim.Adam(
        list(autoencoder.parameters()) + list(r2.parameters()),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    start_epoch = 0
    best_metric = math.inf
    if args.resume is not None:
        start_epoch, best_metric = load_training_checkpoint(
            args.resume,
            autoencoder=autoencoder,
            r2=r2,
            optimizer=optimizer,
            scaler=scaler,
            specs=specs,
            loss_topk_fraction=args.loss_topk_fraction,
            loss_mean_weight=args.loss_mean_weight,
            loss_global_worst_weight=args.loss_global_worst_weight,
            loss_topk_weight=args.loss_topk_weight,
            loss_per_group_worst_weight=args.loss_per_group_worst_weight,
            stage_loss_weights=args.stage_loss_weights,
        )

    print(f"Device: {device}")
    print(f"Teacher feature specs: {[asdict(spec) for spec in specs]}")
    print(f"Teacher parameters (frozen): {count_parameters(teacher):,}")
    print(f"A architecture: {autoencoder.architecture}")
    print(f"A parameters: {count_parameters(autoencoder):,}")
    print(f"R2 parameters: {count_parameters(r2):,}")
    print(
        f"Paper-level defaults: Adam, lr={args.learning_rate:g}, "
        f"batch={args.batch_size}, epochs={args.epochs}, Z={args.latent_dim}."
    )
    print(
        "Exclusive reconstruction loss: "
        f"{args.loss_mean_weight:g} * mean + "
        f"{args.loss_global_worst_weight:g} * global worst + "
        f"{args.loss_topk_weight:g} * top {args.loss_topk_fraction:.2%} worst + "
        f"{args.loss_per_group_worst_weight:g} * per-image worst."
    )
    print(
        "Stage loss weights: "
        + ", ".join(
            f"L{index}={weight:g}"
            for index, weight in enumerate(args.stage_loss_weights, start=1)
        )
    )
    print(
        "Slot Attention loss: "
        f"feature={args.slot_feature_prediction_weight:g}, "
        f"diversity={args.slot_object_diversity_weight:g}, "
        f"overlap={args.slot_object_overlap_weight:g}, "
        f"area-consistency={args.slot_object_consistency_weight:g}, "
        f"commitment={args.slot_object_commitment_weight:g}, "
        f"mask-consistency={args.slot_mask_consistency_weight:g}, "
        f"smoothness={args.slot_smoothness_weight:g}, "
        f"dead-slot={args.slot_dead_slot_weight:g} "
        f"(minimum mass={args.slot_minimum_mass:.2%})."
    )
    if args.r2_head_calibration_epochs > 0:
        print(
            "Terminal R2 contextual-head calibration: "
            f"{args.r2_head_calibration_epochs} clean mean-only epochs from best.pt."
        )

    metrics_path = output_dir / "metrics.csv"
    for epoch in range(start_epoch, args.epochs):
        effective_lambda_r2 = 0.0 if epoch < args.a_warmup_epochs else args.lambda_r2
        start_time = time.perf_counter()

        train_metrics = run_epoch(
            teacher=teacher,
            autoencoder=autoencoder,
            r2=r2,
            loader=train_loader,
            device=device,
            lambda_r2=effective_lambda_r2,
            loss_topk_fraction=args.loss_topk_fraction,
            loss_mean_weight=args.loss_mean_weight,
            loss_global_worst_weight=args.loss_global_worst_weight,
            loss_topk_weight=args.loss_topk_weight,
            loss_per_group_worst_weight=args.loss_per_group_worst_weight,
            stage_loss_weights=args.stage_loss_weights,
            slot_loss_fn=slot_loss_fn,
            optimizer=optimizer,
            scaler=scaler,
            amp=args.amp,
            max_steps=args.max_steps_per_epoch,
            description=f"train {epoch + 1}/{args.epochs}",
        )

        validation_metrics = None
        epoch_calibration: tuple[Tensor, Tensor, int] | None = None
        if validation_loader is not None:
            validation_metrics = run_epoch(
                teacher=teacher,
                autoencoder=autoencoder,
                r2=r2,
                loader=validation_loader,
                device=device,
                lambda_r2=args.lambda_r2,
                loss_topk_fraction=args.loss_topk_fraction,
                loss_mean_weight=args.loss_mean_weight,
                loss_global_worst_weight=args.loss_global_worst_weight,
                loss_topk_weight=args.loss_topk_weight,
                loss_per_group_worst_weight=args.loss_per_group_worst_weight,
                stage_loss_weights=args.stage_loss_weights,
                slot_loss_fn=slot_loss_fn,
                optimizer=None,
                scaler=None,
                amp=args.amp,
                max_steps=args.max_validation_steps,
                description=f"valid {epoch + 1}/{args.epochs}",
            )

            if validation_visual_image is not None and should_visualize(
                epoch + 1,
                args.vis_every,
            ):
                normal_mean, normal_std, calibration_count = (
                    calculate_normal_map_statistics(
                        autoencoder,
                        r2,
                        calibration_loader,
                        device=device,
                        stage_normalized=stage_normalized_v2,
                    )
                )
                epoch_calibration = normal_mean, normal_std, calibration_count
                raw_heat_map = logical_anomaly_map(
                    autoencoder,
                    r2,
                    validation_visual_image,
                    stage_normalized=stage_normalized_v2,
                )
                z_heat_map = standardize_anomaly_map(
                    raw_heat_map,
                    normal_mean,
                    normal_std,
                )
                display_heat_map = standardized_map_for_display(
                    z_heat_map,
                    display_max=args.visualization_z_max,
                )
                assert validation_visual_image_id is not None
                save_validation_visualization(
                    output_dir=output_dir,
                    epoch=epoch + 1,
                    display_map=display_heat_map[0],
                    raw_map=raw_heat_map[0],
                    z_map=z_heat_map[0],
                    image=validation_visual_image[0],
                    normal_mean=normal_mean,
                    normal_std=normal_std,
                    calibration_count=calibration_count,
                    validation_evaluated_count=validation_metrics.samples,
                    validation_population_count=len(validation_loader.dataset),
                    display_max=args.visualization_z_max,
                    validation_image_id=validation_visual_image_id,
                )
                with torch.no_grad(), autocast_context(device, args.amp):
                    _, slot_output = autoencoder.forward_with_slot_output(
                        validation_visual_image,
                    )
                if slot_output is not None:
                    out = {
                        "slot_types": slot_output["slot_types"],
                        "alpha_masks": slot_output["alpha_masks"],
                    }
                    save_slot_visualization(
                        validation_visual_image[0],
                        out,
                        output_dir / "heat_maps" / f"epoch_{epoch + 1:03d}_slot_vis.png",
                        max_slots=20,
                    )

        selection_metric = (
            validation_metrics.loss if validation_metrics is not None else train_metrics.loss
        )
        elapsed = time.perf_counter() - start_time

        row: dict[str, Any] = {
            "epoch": epoch,
            "seconds": elapsed,
            "lambda_r2": effective_lambda_r2,
            "train_loss": train_metrics.loss,
            "train_loss_a": train_metrics.loss_a,
            "train_loss_r2": train_metrics.loss_r2,
            "train_slot_loss": train_metrics.slot_loss,
            "normal_map_count": "",
            "normal_map_mean_average": "",
            "normal_map_std_average": "",
        }
        for level in range(3):
            row[f"train_a_l{level + 1}"] = train_metrics.level_a[level]
            row[f"train_r2_l{level + 1}"] = train_metrics.level_r2[level]
        for name, value in train_metrics.slot_terms.items():
            row[f"train_slot_{name}"] = value
        if validation_metrics is not None:
            row.update(
                {
                    "validation_loss": validation_metrics.loss,
                    "validation_loss_a": validation_metrics.loss_a,
                    "validation_loss_r2": validation_metrics.loss_r2,
                    "validation_slot_loss": validation_metrics.slot_loss,
                }
            )
            for level in range(3):
                row[f"validation_a_l{level + 1}"] = validation_metrics.level_a[level]
                row[f"validation_r2_l{level + 1}"] = validation_metrics.level_r2[level]
            for name, value in validation_metrics.slot_terms.items():
                row[f"validation_slot_{name}"] = value
        if epoch_calibration is not None:
            normal_mean, normal_std, calibration_count = epoch_calibration
            row.update(
                {
                    "normal_map_count": calibration_count,
                    "normal_map_mean_average": float(normal_mean.mean()),
                    "normal_map_std_average": float(normal_std.mean()),
                }
            )
        write_metrics_row(metrics_path, row)

        is_best = selection_metric < best_metric
        save_checkpoint(
            output_dir / "last.pt",
            epoch=epoch,
            autoencoder=autoencoder,
            r2=r2,
            optimizer=optimizer,
            scaler=scaler,
            specs=specs,
            args=args,
            best_metric=min(best_metric, selection_metric),
        )
        if is_best:
            best_metric = selection_metric
            save_checkpoint(
                output_dir / "best.pt",
                epoch=epoch,
                autoencoder=autoencoder,
                r2=r2,
                optimizer=optimizer,
                scaler=scaler,
                specs=specs,
                args=args,
                best_metric=best_metric,
            )
        if epoch_calibration is not None:
            normal_mean, normal_std, calibration_count = epoch_calibration
            calibrated_paths = [output_dir / "last.pt"]
            if is_best:
                calibrated_paths.append(output_dir / "best.pt")
            for checkpoint_path in calibrated_paths:
                write_normal_statistics_to_checkpoint(
                    checkpoint_path,
                    normal_mean=normal_mean,
                    normal_std=normal_std,
                    count=calibration_count,
                    display_max=args.visualization_z_max,
                )

        validation_text = (
            f", valid={validation_metrics.loss:.6f}" if validation_metrics is not None else ""
        )
        print(
            f"Epoch {epoch + 1:03d}/{args.epochs:03d}: "
            f"train={train_metrics.loss:.6f} "
            f"(A={train_metrics.loss_a:.6f}, R2={train_metrics.loss_r2:.6f}, "
            f"Slot={train_metrics.slot_loss:.6f})"
            f"{validation_text}, {elapsed:.1f}s"
        )

    for checkpoint_name in ("best.pt", "last.pt"):
        checkpoint_path = output_dir / checkpoint_name
        if checkpoint_path.is_file():
            _, _, calibration_count = calibrate_saved_checkpoint(
                checkpoint_path,
                autoencoder=autoencoder,
                r2=r2,
                loader=calibration_loader,
                device=device,
                display_max=args.visualization_z_max,
            )
            print(
                f"Calibrated {checkpoint_name} with {calibration_count} "
                "normal training images."
            )

    if args.r2_head_calibration_epochs > 0:
        if not isinstance(r2, LogicalReconstructionNetR2V5):
            raise TypeError(
                "Terminal contextual-head calibration is available only for "
                "the native three-stage R2V5 architecture."
            )
        if validation_loader is None:
            raise ValueError(
                "Terminal contextual-head calibration requires held-out "
                "validation images."
            )
        source_path = output_dir / "best.pt"
        if not source_path.is_file():
            raise FileNotFoundError(
                f"Cannot calibrate contextual heads because {source_path} is missing."
            )
        source_checkpoint = torch.load(
            source_path,
            map_location="cpu",
            weights_only=False,
        )
        load_autoencoder_checkpoint_state(
            autoencoder,
            source_checkpoint["autoencoder"],
        )
        load_r2_checkpoint_state(r2, source_checkpoint["r2"])
        contextual_train_loader = build_contextual_r2_head_loader(args)
        history = calibrate_contextual_r2_heads(
            autoencoder=autoencoder,
            r2=r2,
            train_loader=contextual_train_loader,
            validation_loader=validation_loader,
            device=device,
            epochs=args.r2_head_calibration_epochs,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            amp=args.amp,
        )
        history_path = output_dir / "r2_head_calibration_metrics.json"
        with history_path.open("w", encoding="utf-8") as handle:
            json.dump(history, handle, indent=2)
        contextual_checkpoint_path = output_dir / "best_contextual_heads.pt"
        write_contextual_r2_checkpoint(
            source_path=source_path,
            output_path=contextual_checkpoint_path,
            r2=r2,
            history=history,
        )
        _, _, calibration_count = calibrate_saved_checkpoint(
            contextual_checkpoint_path,
            autoencoder=autoencoder,
            r2=r2,
            loader=calibration_loader,
            device=device,
            display_max=args.visualization_z_max,
        )
        print(
            "Saved terminally calibrated contextual R2 checkpoint to "
            f"{contextual_checkpoint_path} using {calibration_count} normal "
            "calibration images."
        )


# -----------------------------------------------------------------------------
# Smoke test
# -----------------------------------------------------------------------------


def run_smoke_test(args: argparse.Namespace) -> None:
    smoke_seed = 123
    seed_everything(smoke_seed, deterministic=True)
    device = torch.device("cpu")
    # ResNet-18V2 emits a deepest target at image_size / 32.  V9 requires that
    # target to be at least 4 x 4, so 128 is the smallest valid full-path size.
    image_size = 128

    if args.teacher_arch == "ResNet-18":
        smoke_teacher = FrozenMuDeNetTeacher(embedding_channels=8)
    elif args.teacher_arch == "ResNet-18V2":
        smoke_teacher = FrozenMuDeNetTeacherV2(embedding_channels=8)
    elif args.teacher_arch == "MuDeNetReplicate":
        smoke_teacher = LightweightMuDeNetTeacherReplication(
            embedding_channels=8,
            hidden_channels=8,
        )
    else:
        raise ValueError(f"Unsupported teacher architecture: {args.teacher_arch}")
    teacher = FrozenTeacherAdapter(smoke_teacher.to(device))
    specs = infer_teacher_specs(teacher, image_size, device)

    smoke_args = argparse.Namespace(
        image_size=image_size,
        latent_dim=8,
        a_base_channels=8,
        a_max_channels=32,
        r2_width=8,
        autoencoder_architecture=args.autoencoder_architecture,
    )
    autoencoder, r2 = create_logical_models(smoke_args, specs, device)
    optimizer = torch.optim.Adam(
        list(autoencoder.parameters()) + list(r2.parameters()),
        lr=1e-3,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    slot_loss_fn = build_slot_attention_loss(args, device)

    dataset = SyntheticPairedNormalDataset(length=4, image_size=image_size, seed=smoke_seed)
    loader = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0)

    teacher_before = tensor_state_checksum(teacher)
    autoencoder_before = tensor_state_checksum(autoencoder)
    r2_before = tensor_state_checksum(r2)

    metrics = run_epoch(
        teacher=teacher,
        autoencoder=autoencoder,
        r2=r2,
        loader=loader,
        device=device,
        lambda_r2=1.0,
        loss_topk_fraction=args.loss_topk_fraction,
        loss_mean_weight=args.loss_mean_weight,
        loss_global_worst_weight=args.loss_global_worst_weight,
        loss_topk_weight=args.loss_topk_weight,
        loss_per_group_worst_weight=args.loss_per_group_worst_weight,
        stage_loss_weights=args.stage_loss_weights,
        slot_loss_fn=slot_loss_fn,
        optimizer=optimizer,
        scaler=scaler,
        amp=False,
        max_steps=2,
        description="smoke",
    )

    teacher_after = tensor_state_checksum(teacher)
    autoencoder_after = tensor_state_checksum(autoencoder)
    r2_after = tensor_state_checksum(r2)

    sample = primary_image_view(next(iter(loader))).to(device)
    with torch.no_grad():
        teacher_maps = teacher(sample)
        autoencoder_maps = autoencoder(sample)
        r2_maps = r2(sample)
        heat_map = logical_anomaly_map(
            autoencoder,
            r2,
            sample,
            stage_normalized=args.teacher_arch == "ResNet-18V2",
        )

    assert_aligned_feature_maps(autoencoder_maps, teacher_maps, "A", "T")
    assert_aligned_feature_maps(r2_maps, autoencoder_maps, "R2", "A")

    checks = {
        "finite_loss": math.isfinite(metrics.loss),
        "teacher_frozen": teacher_before == teacher_after,
        "autoencoder_updated": not math.isclose(autoencoder_before, autoencoder_after, abs_tol=1e-12),
        "r2_updated": not math.isclose(r2_before, r2_after, abs_tol=1e-12),
        "heat_map_shape": tuple(heat_map.shape) == (2, 1, image_size, image_size),
        "heat_map_finite": bool(torch.isfinite(heat_map).all()),
        "three_aligned_levels": len(specs) == 3,
    }

    failed = [name for name, passed in checks.items() if not passed]
    report = {
        "status": "PASS" if not failed else "FAIL",
        "loss": metrics.loss,
        "loss_a": metrics.loss_a,
        "loss_r2": metrics.loss_r2,
        "slot_loss": metrics.slot_loss,
        "slot_terms": metrics.slot_terms,
        "teacher_specs": [asdict(spec) for spec in specs],
        "heat_map_shape": list(heat_map.shape),
        "checks": checks,
    }

    output_path = args.smoke_report.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print(json.dumps(report, indent=2))
    if failed:
        raise RuntimeError(f"Smoke test failed checks: {failed}")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train only the MuDeNet logical module (A, R2).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/mudenet_logical"))
    parser.add_argument("--teacher-checkpoint", type=Path, default=None)
    parser.add_argument(
        "--teacher-arch",
        choices=("ResNet-18V2","ResNet-18", "MuDeNetReplicate"),
        required=True,
        help=(
            "Teacher architecture used for state-dict checkpoints: ResNet-18 "
            "selects FrozenMuDeNetTeacher; MuDeNetReplicate selects "
            "LightweightMuDeNetTeacherReplication. ResNet-18V2 selects FrozenMuDeNetTeacherV2."
        ),
    )
    parser.add_argument(
        "--teacher-format",
        choices=("state_dict", "torchscript"),
        default="state_dict",
    )
    parser.add_argument("--teacher-channels", type=int, default=128)
    parser.add_argument("--teacher-width", type=int, default=128)
    parser.add_argument("--teacher-nonstrict", action="store_true")
    parser.add_argument(
        "--allow-missing-teacher-checkpoint",
        action="store_true",
        help=argparse.SUPPRESS,
    )

    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--latent-dim", type=int, default=256)
    parser.add_argument("--a-base-channels", type=int, default=32)
    parser.add_argument("--a-max-channels", type=int, default=256)
    parser.add_argument("--r2-width", type=int, default=128)
    parser.add_argument(
        "--autoencoder-architecture",
        choices=(
            SPATIAL_LATENT_AUTOENCODER_ARCHITECTURE,
            GLOBAL_LATENT_AUTOENCODER_ARCHITECTURE,
        ),
        default=GLOBAL_LATENT_AUTOENCODER_ARCHITECTURE,
        help=(
            "A architecture. The default uses YOLOv11BackboneVariantV55 to "
            "produce a 1x1 global latent and TransposeDecoderV6 to reconstruct "
            "the three feature stages; the spatial option preserves the "
            "stride-32 feature grid."
        ),
    )

    # Paper-reported defaults: Adam, 1e-3, batch 8, 500 epochs.
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--lambda-r2", type=float, default=1.0)
    parser.add_argument(
        "--loss-topk-fraction",
        type=float,
        default=0.05,
        help=(
            "Fraction of still-unassigned spatial residuals included in the "
            "exclusive top-k term of the non-dilutable reconstruction loss."
        ),
    )
    parser.add_argument(
        "--loss-mean-weight",
        type=float,
        default=1.0,
        help="Weight of the mean over locations not assigned to a hard term.",
    )
    parser.add_argument(
        "--loss-global-worst-weight",
        type=float,
        default=0.05,
        help="Weight of the exclusive single worst spatial error in the batch.",
    )
    parser.add_argument(
        "--loss-topk-weight",
        type=float,
        default=0.25,
        help="Weight of the exclusive mean top-k spatial error.",
    )
    parser.add_argument(
        "--loss-per-group-worst-weight",
        type=float,
        default=0.05,
        help="Weight of the exclusive average per-image worst spatial error.",
    )
    parser.add_argument(
        "--stage-loss-weights",
        type=float,
        nargs=3,
        metavar=("L1", "L2", "L3"),
        default=DEFAULT_STAGE_LOSS_WEIGHTS,
        help=(
            "Normalized weights for the independently averaged stage 1, 2, "
            "and 3 reconstruction losses."
        ),
    )
    parser.add_argument(
        "--a-warmup-epochs",
        type=int,
        default=0,
        help="Optional A-only warm-up before enabling L_R2.",
    )
    parser.add_argument(
        "--r2-head-calibration-epochs",
        type=int,
        default=argparse.SUPPRESS,
        help=(
            "Clean mean-only terminal epochs that freeze A and the R2 encoder "
            "and fit only contextual R2 heads from best.pt. Defaults to 50 for "
            "ResNet-18V2 and 0 for other teachers."
        ),
    )
    parser.add_argument(
        "--slot-feature-prediction-weight",
        type=float,
        default=1.0,
        help="Weight for Slot Attention feature reconstruction/prediction.",
    )
    parser.add_argument(
        "--slot-object-diversity-weight",
        type=float,
        default=0.05,
        help="Weight penalizing similar object-slot vectors.",
    )
    parser.add_argument(
        "--slot-object-overlap-weight",
        type=float,
        default=0.05,
        help="Weight penalizing overlapping object masks.",
    )
    parser.add_argument(
        "--slot-object-consistency-weight",
        type=float,
        default=0.10,
        help="Weight for combined object-area consistency between photometric views.",
    )
    parser.add_argument(
        "--slot-object-commitment-weight",
        type=float,
        default=0.10,
        help="Weight for Hungarian-matched object-slot vector consistency.",
    )
    parser.add_argument(
        "--slot-mask-consistency-weight",
        type=float,
        default=0.10,
        help="Weight for Hungarian-matched object-mask IoU consistency.",
    )
    parser.add_argument(
        "--slot-smoothness-weight",
        type=float,
        default=0.01,
        help="Weak weight for spatial total-variation mask smoothness.",
    )
    parser.add_argument(
        "--slot-dead-slot-weight",
        type=float,
        default=0.05,
        help=(
            "Weight for the object-slot minimum-mass penalty; this prevents "
            "dead slots without requiring equal-area masks."
        ),
    )
    parser.add_argument(
        "--slot-minimum-mass",
        type=float,
        default=0.01,
        help="Minimum average object-mask mass used only by the dead-slot penalty.",
    )
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument(
        "--vis-every",
        type=int,
        default=10,
        help="Save validation heat-map visualizations every N epochs; 0 disables them.",
    )
    parser.add_argument(
        "--visualization-z-max",
        type=float,
        default=6.0,
        help=(
            "Fixed positive z-score mapped to the hottest validation and "
            "inference display color."
        ),
    )
    parser.add_argument("--augmentation", choices=("none", "light"), default="light")
    parser.add_argument("--num-workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--max-steps-per-epoch", type=int, default=None)
    parser.add_argument("--max-validation-steps", type=int, default=None)

    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument(
        "--smoke-report",
        type=Path,
        default=Path("/mnt/data/mudenet_logical_smoke_report.json"),
    )

    args = parser.parse_args()
    if not args.smoke_test and args.data_root is None:
        parser.error("--data-root is required unless --smoke-test is used.")
    if args.epochs <= 0:
        parser.error("--epochs must be positive.")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive.")
    if args.lambda_r2 < 0:
        parser.error("--lambda-r2 must be non-negative.")
    if not 0.0 < args.loss_topk_fraction <= 1.0:
        parser.error("--loss-topk-fraction must be in (0, 1].")
    loss_weights = (
        args.loss_mean_weight,
        args.loss_global_worst_weight,
        args.loss_topk_weight,
        args.loss_per_group_worst_weight,
    )
    if any(weight < 0.0 for weight in loss_weights):
        parser.error("Non-dilutable loss weights must be non-negative.")
    if not any(weight > 0.0 for weight in loss_weights):
        parser.error("At least one non-dilutable loss weight must be positive.")
    try:
        args.stage_loss_weights = validate_stage_loss_weights(
            args.stage_loss_weights
        )
    except ValueError as error:
        parser.error(str(error))
    if args.a_warmup_epochs < 0:
        parser.error("--a-warmup-epochs must be non-negative.")
    if not hasattr(args, "r2_head_calibration_epochs"):
        args.r2_head_calibration_epochs = (
            50 if args.teacher_arch == "ResNet-18V2" else 0
        )
    if args.r2_head_calibration_epochs < 0:
        parser.error("--r2-head-calibration-epochs must be non-negative.")
    slot_weights = (
        args.slot_feature_prediction_weight,
        args.slot_object_diversity_weight,
        args.slot_object_overlap_weight,
        args.slot_object_consistency_weight,
        args.slot_object_commitment_weight,
        args.slot_mask_consistency_weight,
        args.slot_dead_slot_weight,
        args.slot_smoothness_weight,
    )
    if any(not math.isfinite(weight) or weight < 0.0 for weight in slot_weights):
        parser.error("Slot Attention loss weights must be finite and non-negative.")
    if not any(weight > 0.0 for weight in slot_weights):
        parser.error("At least one Slot Attention loss weight must be positive.")
    if not math.isfinite(args.slot_minimum_mass) or args.slot_minimum_mass < 0.0:
        parser.error("--slot-minimum-mass must be finite and non-negative.")
    if args.vis_every < 0:
        parser.error("--vis-every must be non-negative.")
    if not math.isfinite(args.visualization_z_max) or args.visualization_z_max <= 0.0:
        parser.error("--visualization-z-max must be positive and finite.")
    return args


def main() -> None:
    args = parse_args()
    if args.smoke_test:
        run_smoke_test(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
