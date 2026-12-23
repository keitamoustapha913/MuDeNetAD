from __future__ import annotations

import argparse
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from PIL import Image

import inference_mudenet_logical as inference
import train_mudenet_logical as training
from slot_attention_v3.slot_attention_v3_loss import SlotAttentionLoss, full_feature_prediction_loss
from slot_attention_v3.slot_attention_v3_visualisation import save_slot_visualization


def small_specs() -> tuple[training.FeatureSpec, training.FeatureSpec, training.FeatureSpec]:
    spec = training.FeatureSpec(channels=64, height=8, width=8)
    return spec, spec, spec


def small_model_args() -> argparse.Namespace:
    return argparse.Namespace(
        image_size=32,
        latent_dim=32,
        a_base_channels=4,
        a_max_channels=16,
        r2_width=4,
    )


def populated_optimizer(models: tuple[nn.Module, ...]) -> torch.optim.Adam:
    parameters = [parameter for model in models for parameter in model.parameters()]
    optimizer = torch.optim.Adam(parameters, lr=1e-3)
    for parameter in parameters:
        parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return optimizer


def legacy_grouped_state(
    dense_state: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    legacy = {key: value.clone() for key, value in dense_state.items()}
    expected_dense: dict[str, torch.Tensor] = {}
    for key, dense_weight in dense_state.items():
        if not (
            key.startswith("decoders.")
            and key.endswith(".weight")
            and dense_weight.ndim == 4
            and dense_weight.shape[0] == 32
            and dense_weight.shape[1] in {2, 64}
        ):
            continue
        groups = 32
        in_per_group = dense_weight.shape[0] // groups
        out_per_group = 2
        grouped = dense_weight.new_empty(32, 2, *dense_weight.shape[2:])
        expanded = dense_weight.new_zeros(32, 64, *dense_weight.shape[2:])
        for group in range(groups):
            input_start = group * in_per_group
            output_start = group * out_per_group
            if dense_weight.shape[1] == 64:
                block = dense_weight[
                    input_start : input_start + in_per_group,
                    output_start : output_start + out_per_group,
                ]
            else:
                block = dense_weight[input_start : input_start + in_per_group]
            grouped[input_start : input_start + in_per_group].copy_(block)
            expanded[
                input_start : input_start + in_per_group,
                output_start : output_start + out_per_group,
            ].copy_(block)
        legacy[key] = grouped
        expected_dense[key] = expanded
    if len(expected_dense) != 3:
        raise AssertionError(f"Expected three grouped decoder weights, got {expected_dense}")
    return legacy, expected_dense


def checkpoint_configuration() -> dict[str, object]:
    return {
        **vars(small_model_args()),
        "loss_topk_fraction": 0.05,
        "loss_mean_weight": 1.0,
        "loss_global_worst_weight": 0.05,
        "loss_topk_weight": 0.25,
        "loss_per_group_worst_weight": 0.05,
        "stage_loss_weights": training.DEFAULT_STAGE_LOSS_WEIGHTS,
    }


class FakeEmbeddingBuilder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        for level, channels in ((1, 64), (2, 64), (3, 128)):
            self.register_buffer(f"t{level}_mean", torch.zeros(1, channels, 1, 1))
            self.register_buffer(f"t{level}_std", torch.ones(1, channels, 1, 1))
        self.register_buffer("statistics_ready", torch.tensor(False))


class FakeCalibratedTeacher(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding_builder = FakeEmbeddingBuilder()

    def forward(
        self,
        image: torch.Tensor,
        normalize: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sample_value = image[:, :1, :1, :1]
        descriptors = (
            sample_value.expand(-1, 64, 2, 2),
            (2.0 * sample_value).expand(-1, 64, 1, 1),
            (3.0 * sample_value).expand(-1, 128, 1, 1),
        )
        if not normalize:
            return descriptors

        owner = self.embedding_builder
        return tuple(
            (descriptor - getattr(owner, f"t{level}_mean"))
            / getattr(owner, f"t{level}_std")
            for level, descriptor in enumerate(descriptors, start=1)
        )


class TeacherStatisticsOwnershipTests(unittest.TestCase):
    def test_calibration_updates_nested_embedding_builder_buffers(self) -> None:
        teacher = training.FrozenTeacherAdapter(FakeCalibratedTeacher())
        images = torch.tensor([1.0, 3.0]).view(2, 1, 1, 1).expand(-1, 3, 2, 2)

        statistics_ready = training.calibrate_teacher_statistics(
            teacher=teacher,
            data_loader=[images],
            device=torch.device("cpu"),
        )

        owner = teacher.teacher.embedding_builder
        self.assertIs(statistics_ready, owner.statistics_ready)
        self.assertTrue(bool(statistics_ready.item()))
        torch.testing.assert_close(owner.t1_mean, torch.full_like(owner.t1_mean, 2.0))
        torch.testing.assert_close(owner.t1_std, torch.full_like(owner.t1_std, 1.0))
        torch.testing.assert_close(owner.t2_mean, torch.full_like(owner.t2_mean, 4.0))
        torch.testing.assert_close(owner.t2_std, torch.full_like(owner.t2_std, 2.0))
        torch.testing.assert_close(owner.t3_mean, torch.full_like(owner.t3_mean, 6.0))
        torch.testing.assert_close(owner.t3_std, torch.full_like(owner.t3_std, 3.0))

        normalized = teacher(images)
        for descriptor in normalized:
            torch.testing.assert_close(descriptor.mean(), torch.tensor(0.0))
            torch.testing.assert_close(descriptor.std(unbiased=False), torch.tensor(1.0))


class V2StageBalancedObjectiveTests(unittest.TestCase):
    @staticmethod
    def _constant_maps(values: tuple[float, float, float]) -> tuple[torch.Tensor, ...]:
        shapes = ((64, 80, 80), (64, 40, 40), (128, 20, 20))
        return tuple(
            torch.full((1, channels, height, width), value)
            for value, (channels, height, width) in zip(values, shapes)
        )

    def test_stage_losses_are_combined_with_explicit_normalized_weights(self) -> None:
        teacher_maps = self._constant_maps((0.0, 0.0, 0.0))
        autoencoder_maps = self._constant_maps((1.0, 2.0, 3.0))
        r2_maps = tuple(feature.clone() for feature in autoencoder_maps)

        total, loss_a, loss_r2, level_a, _ = training.logical_losses(
            teacher_maps=teacher_maps,
            autoencoder_maps=autoencoder_maps,
            r2_maps=r2_maps,
            lambda_r2=1.0,
            loss_topk_fraction=0.05,
            loss_mean_weight=1.0,
            loss_global_worst_weight=0.0,
            loss_topk_weight=0.0,
            loss_per_group_worst_weight=0.0,
            stage_loss_weights=(0.25, 0.35, 0.40),
        )

        expected_levels = (1.0, 4.0, 9.0)
        for actual, expected in zip(level_a, expected_levels):
            torch.testing.assert_close(actual, torch.tensor(expected))
        expected_a = torch.tensor(0.25 * 1.0 + 0.35 * 4.0 + 0.40 * 9.0)
        torch.testing.assert_close(loss_a, expected_a)
        torch.testing.assert_close(loss_r2, torch.tensor(0.0))
        torch.testing.assert_close(total, expected_a)

    def test_anomaly_map_uses_native_channel_means_before_final_resize(self) -> None:
        autoencoder_maps = self._constant_maps((1.0, 2.0, 3.0))
        r2_maps = self._constant_maps((0.0, 0.0, 0.0))

        class StaticMaps(nn.Module):
            def __init__(self, maps: tuple[torch.Tensor, ...]) -> None:
                super().__init__()
                self.maps = maps

            def forward(self, _image: torch.Tensor) -> tuple[torch.Tensor, ...]:
                return self.maps

        interpolation_inputs: list[tuple[int, ...]] = []
        real_interpolate = training.F.interpolate

        def record_interpolate(inputs: torch.Tensor, *args, **kwargs) -> torch.Tensor:
            interpolation_inputs.append(tuple(inputs.shape))
            return real_interpolate(inputs, *args, **kwargs)

        image = torch.zeros(1, 3, 640, 640)
        with mock.patch.object(
            training.F,
            "interpolate",
            side_effect=record_interpolate,
        ):
            anomaly_map = training.logical_anomaly_map(
                StaticMaps(autoencoder_maps),
                StaticMaps(r2_maps),
                image,
                output_size=(640, 640),
                stage_normalized=True,
            )

        self.assertEqual(tuple(anomaly_map.shape), (1, 1, 640, 640))
        torch.testing.assert_close(
            anomaly_map,
            torch.full_like(anomaly_map, (1.0 + 4.0 + 9.0) / 3.0),
        )
        self.assertEqual(
            interpolation_inputs,
            [
                (1, 1, 40, 40),
                (1, 1, 20, 20),
                (1, 1, 80, 80),
            ],
        )


class SpatialLatentAutoencoderTests(unittest.TestCase):
    def test_encoder_preserves_the_20_by_20_spatial_latent(self) -> None:
        encoder = training.YOLOv11BackboneVariantV32Spatial(
            in_channels=3,
            latent_dim=32,
        )

        latent = encoder(torch.zeros(1, 3, 640, 640))

        self.assertEqual(tuple(latent.shape), (1, 32, 20, 20))
        self.assertFalse(
            any(isinstance(layer, nn.AdaptiveAvgPool2d) for layer in encoder.modules())
        )

    def test_spatial_decoders_generate_native_v2_stage_shapes(self) -> None:
        specs = (
            training.FeatureSpec(channels=64, height=80, width=80),
            training.FeatureSpec(channels=64, height=40, width=40),
            training.FeatureSpec(channels=128, height=20, width=20),
        )
        args = argparse.Namespace(
            image_size=640,
            latent_dim=32,
            a_base_channels=32,
            a_max_channels=256,
            r2_width=128,
            autoencoder_architecture=training.SPATIAL_LATENT_AUTOENCODER_ARCHITECTURE,
        )
        autoencoder, _ = training.create_logical_models(
            args,
            specs,
            torch.device("cpu"),
        )
        latent_shapes: list[tuple[int, ...]] = []
        hook = autoencoder.encoder.register_forward_hook(
            lambda _module, _inputs, output: latent_shapes.append(tuple(output.shape))
        )
        try:
            outputs = autoencoder(torch.zeros(1, 3, 640, 640))
        finally:
            hook.remove()

        self.assertEqual(latent_shapes, [(1, 32, 20, 20)])
        self.assertEqual(
            [tuple(output.shape) for output in outputs],
            [(1, 64, 80, 80), (1, 64, 40, 40), (1, 128, 20, 20)],
        )

    def test_global_latent_architecture_uses_v76_encoder_and_v9_decoders(self) -> None:
        specs = (
            training.FeatureSpec(channels=64, height=80, width=80),
            training.FeatureSpec(channels=64, height=40, width=40),
            training.FeatureSpec(channels=128, height=20, width=20),
        )
        args = argparse.Namespace(
            image_size=640,
            latent_dim=32,
            a_base_channels=32,
            a_max_channels=256,
            r2_width=128,
            autoencoder_architecture=training.GLOBAL_LATENT_AUTOENCODER_ARCHITECTURE,
        )
        autoencoder, _ = training.create_logical_models(
            args,
            specs,
            torch.device("cpu"),
        )
        autoencoder.train()

        # Reproduce the mixed-precision boundary used by CUDA training. The
        # Slot Attention submodel must retain one float32 dtype even when its
        # convolutional input was produced under autocast.
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            (
                latent,
                target_tokens,
                reconstructed_tokens,
                slot_types,
                alpha_masks,
                slots,
                primary_assignments,
            ) = (
                autoencoder.encoder(torch.zeros(1, 3, 640, 640))
            )

        self.assertEqual(
            training.GLOBAL_LATENT_AUTOENCODER_ARCHITECTURE,
            "yolov11_v76_soft_slot_initializer_v1_transpose_decoder_v9_dense_v1",
        )
        self.assertEqual(
            autoencoder.architecture,
            training.GLOBAL_LATENT_AUTOENCODER_ARCHITECTURE,
        )
        self.assertIsInstance(
            autoencoder.encoder,
            training.YOLOv11BackboneVariantV76,
        )
        self.assertTrue(
            all(
                isinstance(decoder, training.TransposeDecoderV9)
                for decoder in autoencoder.decoders
            )
        )
        self.assertEqual(tuple(latent.shape), (1, 32, 1, 1))
        self.assertEqual(target_tokens.dtype, torch.float32)
        self.assertEqual(reconstructed_tokens.dtype, torch.float32)
        self.assertEqual(slot_types.dtype, torch.long)
        self.assertEqual(alpha_masks.dtype, torch.float32)
        self.assertEqual(tuple(slot_types.shape), (19,))
        self.assertEqual(tuple(alpha_masks.shape), (1, 19, 20, 20))
        self.assertEqual(tuple(slots.shape), (1, 19, 64))
        self.assertEqual(tuple(primary_assignments.shape), (1, 19, 400))
        self.assertEqual(int((slot_types == 0).sum()), 16)
        self.assertEqual(int((slot_types == 1).sum()), 2)
        self.assertEqual(int((slot_types == 2).sum()), 1)
        slot_loss = full_feature_prediction_loss(reconstructed_tokens, target_tokens)
        self.assertTrue(bool(torch.isfinite(slot_loss)))

        maps, slot_output = autoencoder.forward_with_slot_output(
            torch.zeros(1, 3, 640, 640)
        )
        self.assertEqual(
            [tuple(value.shape) for value in maps],
            [(1, 64, 80, 80), (1, 64, 40, 40), (1, 128, 20, 20)],
        )
        self.assertIsNotNone(slot_output)
        assert slot_output is not None
        self.assertEqual(set(slot_output), {
            "teacher_tokens",
            "reconstruction",
            "slot_types",
            "alpha_masks",
            "slots",
            "assign",
            "primary_assignments",
        })
        terms = SlotAttentionLoss().components(slot_output, slot_output)
        self.assertTrue(bool(torch.isfinite(terms["total"])))

    def test_paired_slot_views_share_geometry_without_augmentation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "normal.png"
            Image.new("RGB", (16, 24), (64, 128, 192)).save(image_path)
            spatial, view1, view2 = training.build_paired_slot_transforms(32, "none")
            dataset = training.PairedNormalImageDataset(
                [image_path],
                spatial_transform=spatial,
                view1_transform=view1,
                view2_transform=view2,
            )
            first, second = dataset[0]
        self.assertEqual(tuple(first.shape), (3, 32, 32))
        self.assertTrue(torch.equal(first, second))

    def test_slot_visualization_accepts_a_single_fixed_validation_image(self) -> None:
        out = {
            "slot_types": torch.tensor([0, 1, 2]),
            "alpha_masks": torch.rand(1, 3, 4, 4),
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "epoch_010_slot_vis.png"
            save_slot_visualization(
                torch.zeros(3, 16, 16),
                out,
                path,
                max_slots=12,
            )
            self.assertTrue(path.is_file())


def native_v2_specs(
    image_size: int = 32,
) -> tuple[training.FeatureSpec, training.FeatureSpec, training.FeatureSpec]:
    return (
        training.FeatureSpec(channels=4, height=image_size // 8, width=image_size // 8),
        training.FeatureSpec(channels=5, height=image_size // 16, width=image_size // 16),
        training.FeatureSpec(channels=6, height=image_size // 32, width=image_size // 32),
    )


class ContextualResidualR2HeadTests(unittest.TestCase):
    def test_zero_initialized_correction_preserves_projection_output(self) -> None:
        torch.manual_seed(11)
        head = training.ContextualResidualR2Head(3, 5)
        features = torch.randn(2, 3, 7, 7)

        expected = head.projection(features)
        actual = head(features)

        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
        torch.testing.assert_close(
            head.correction.weight,
            torch.zeros_like(head.correction.weight),
            rtol=0.0,
            atol=0.0,
        )

    def test_off_center_kernel_mixes_neighboring_locations(self) -> None:
        head = training.ContextualResidualR2Head(1, 1)
        features = torch.zeros(1, 1, 5, 5)
        features[0, 0, 2, 2] = 1.0
        with torch.no_grad():
            head.projection.weight.fill_(1.0)
            head.projection.bias.zero_()
            head.correction.weight.zero_()
            head.correction.weight[0, 0, 1, 0] = 1.0

        output = head(features)
        expected = head.projection(
            features
            + F.conv2d(
                features,
                head.correction.weight,
                padding=1,
            )
        )

        torch.testing.assert_close(output, expected)
        self.assertEqual(int(torch.count_nonzero(output)), 2)

    def test_r2_v5_uses_contextual_heads_at_all_native_stages(self) -> None:
        model = training.LogicalReconstructionNetR2V5(
            image_size=32,
            output_specs=native_v2_specs(),
        ).eval()

        outputs = model(torch.zeros(2, 3, 32, 32))

        self.assertTrue(
            all(
                isinstance(head, training.ContextualResidualR2Head)
                for head in model.heads
            )
        )
        self.assertEqual(
            [tuple(output.shape) for output in outputs],
            [(2, 4, 4, 4), (2, 5, 2, 2), (2, 6, 1, 1)],
        )


def legacy_linear_r2_state(
    contextual_state: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    legacy: dict[str, torch.Tensor] = {}
    for key, value in contextual_state.items():
        if ".correction." in key:
            continue
        if ".projection." in key:
            key = key.replace(".projection.", ".")
        legacy[key] = value.clone()
    return legacy


class ContextualR2CheckpointMigrationTests(unittest.TestCase):
    def test_linear_heads_migrate_to_zero_residual_contextual_heads(self) -> None:
        source = training.LogicalReconstructionNetR2V5(
            image_size=32,
            output_specs=native_v2_specs(),
        ).eval()
        with torch.no_grad():
            for head in source.heads:
                head.projection.weight.normal_()
                head.projection.bias.normal_()
        legacy = legacy_linear_r2_state(dict(source.state_dict()))
        destination = training.LogicalReconstructionNetR2V5(
            image_size=32,
            output_specs=native_v2_specs(),
        ).eval()

        migrated_keys = training.load_r2_checkpoint_state(destination, legacy)

        self.assertEqual(
            set(migrated_keys),
            {
                "heads.0.weight",
                "heads.0.bias",
                "heads.1.weight",
                "heads.1.bias",
                "heads.2.weight",
                "heads.2.bias",
            },
        )
        for index, head in enumerate(destination.heads):
            torch.testing.assert_close(
                head.projection.weight,
                legacy[f"heads.{index}.weight"],
            )
            torch.testing.assert_close(
                head.projection.bias,
                legacy[f"heads.{index}.bias"],
            )
            torch.testing.assert_close(
                head.correction.weight,
                torch.zeros_like(head.correction.weight),
                rtol=0.0,
                atol=0.0,
            )

    def test_unrelated_r2_state_mismatch_remains_strict(self) -> None:
        model = training.LogicalReconstructionNetR2V5(
            image_size=32,
            output_specs=native_v2_specs(),
        )
        state = dict(model.state_dict())
        encoder_key = next(
            key
            for key in state
            if key.startswith("encoder.") and key.endswith("weight")
        )
        state[encoder_key] = state[encoder_key][:-1].clone()

        with self.assertRaises(RuntimeError):
            training.load_r2_checkpoint_state(model, state)

    def test_inference_loader_uses_contextual_head_migration(self) -> None:
        source_r2 = training.LogicalReconstructionNetR2V5(
            image_size=32,
            output_specs=native_v2_specs(),
        ).eval()
        legacy = legacy_linear_r2_state(dict(source_r2.state_dict()))
        destination_r2 = training.LogicalReconstructionNetR2V5(
            image_size=32,
            output_specs=native_v2_specs(),
        ).eval()

        class EmptyAutoencoder(nn.Module):
            architecture = training.GLOBAL_LATENT_AUTOENCODER_ARCHITECTURE

        autoencoder = EmptyAutoencoder()
        checkpoint = {
            "feature_specs": [vars(spec) for spec in native_v2_specs()],
            "autoencoder": autoencoder.state_dict(),
            "r2": legacy,
            "autoencoder_architecture": autoencoder.architecture,
            "configuration": {
                "image_size": 32,
                "latent_dim": 8,
                "a_base_channels": 4,
                "a_max_channels": 16,
                "r2_width": 8,
                "teacher_arch": "ResNet-18V2",
            },
            "normal_map_mean": torch.zeros(1, 1, 32, 32),
            "normal_map_std": torch.ones(1, 1, 32, 32),
            "normal_map_count": 3,
            "visualization_z_max": 6.0,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "linear_heads.pt"
            torch.save(checkpoint, path)
            with mock.patch.object(
                inference,
                "create_logical_models",
                return_value=(autoencoder, destination_r2),
            ):
                loaded_r2 = inference.load_logical_models(
                    path,
                    torch.device("cpu"),
                )[1]

        for index, head in enumerate(loaded_r2.heads):
            torch.testing.assert_close(
                head.projection.weight,
                legacy[f"heads.{index}.weight"],
            )
            torch.testing.assert_close(
                head.correction.weight,
                torch.zeros_like(head.correction.weight),
            )


class ToyStageAutoencoder(nn.Module):
    def __init__(self, specs: tuple[training.FeatureSpec, ...]) -> None:
        super().__init__()
        self.specs = specs
        self.scale = nn.Parameter(torch.tensor(0.75))

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, ...]:
        base = image.mean(dim=1, keepdim=True) * self.scale
        return tuple(
            F.interpolate(
                base,
                size=(spec.height, spec.width),
                mode="bilinear",
                align_corners=False,
            ).expand(-1, spec.channels, -1, -1)
            for spec in self.specs
        )


class ContextualR2HeadCalibrationTests(unittest.TestCase):
    def make_models_and_loaders(self):
        torch.manual_seed(19)
        specs = native_v2_specs()
        autoencoder = ToyStageAutoencoder(specs)
        r2 = training.LogicalReconstructionNetR2V5(
            image_size=32,
            output_specs=specs,
        )
        images = torch.randn(6, 3, 32, 32)
        train_loader = DataLoader(images[:4], batch_size=2, shuffle=False)
        validation_loader = DataLoader(images[4:], batch_size=2, shuffle=False)
        return specs, autoencoder, r2, train_loader, validation_loader

    def test_calibration_updates_only_contextual_heads(self) -> None:
        _, autoencoder, r2, train_loader, validation_loader = (
            self.make_models_and_loaders()
        )
        a_before = {key: value.clone() for key, value in autoencoder.state_dict().items()}
        encoder_before = {key: value.clone() for key, value in r2.encoder.state_dict().items()}
        heads_before = {key: value.clone() for key, value in r2.heads.state_dict().items()}

        history = training.calibrate_contextual_r2_heads(
            autoencoder=autoencoder,
            r2=r2,
            train_loader=train_loader,
            validation_loader=validation_loader,
            device=torch.device("cpu"),
            epochs=2,
            learning_rate=1e-3,
            weight_decay=0.0,
            amp=False,
        )

        for key, expected in a_before.items():
            torch.testing.assert_close(autoencoder.state_dict()[key], expected)
        for key, expected in encoder_before.items():
            torch.testing.assert_close(r2.encoder.state_dict()[key], expected)
        self.assertTrue(
            any(
                not torch.equal(value, heads_before[key])
                for key, value in r2.heads.state_dict().items()
            )
        )
        self.assertEqual(len(history), 3)
        self.assertEqual([row["epoch"] for row in history], [0, 1, 2])
        self.assertFalse(autoencoder.training)
        self.assertFalse(r2.encoder.training)

    def test_calibration_uses_plain_equal_stage_mean(self) -> None:
        _, autoencoder, r2, train_loader, validation_loader = (
            self.make_models_and_loaders()
        )

        with mock.patch.object(
            training,
            "non_dilutable_reconstruction_loss",
            side_effect=AssertionError("hard loss must not be used"),
        ):
            history = training.calibrate_contextual_r2_heads(
                autoencoder=autoencoder,
                r2=r2,
                train_loader=train_loader,
                validation_loader=validation_loader,
                device=torch.device("cpu"),
                epochs=1,
                learning_rate=1e-3,
                weight_decay=0.0,
                amp=False,
            )

        self.assertEqual(history[-1]["objective"], "equal_stage_plain_mean_mse")
        self.assertEqual(len(history[-1]["validation_stage_mse"]), 3)
        self.assertEqual(history[-1]["validation_images"], 2)

    def test_calibrated_checkpoint_is_inference_only_and_loadable(self) -> None:
        specs, autoencoder, r2, _, _ = self.make_models_and_loaders()
        optimizer = torch.optim.Adam(
            list(autoencoder.parameters()) + list(r2.parameters()),
            lr=1e-3,
        )
        source = {
            "epoch": 4,
            "autoencoder": autoencoder.state_dict(),
            "r2": r2.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": {},
            "feature_specs": [vars(spec) for spec in specs],
            "autoencoder_architecture": training.GLOBAL_LATENT_AUTOENCODER_ARCHITECTURE,
            "configuration": {
                "image_size": 32,
                "latent_dim": 8,
                "a_base_channels": 4,
                "a_max_channels": 16,
                "r2_width": 8,
                "teacher_arch": "ResNet-18V2",
            },
            "normal_map_mean": torch.zeros(1, 1, 32, 32),
            "normal_map_std": torch.ones(1, 1, 32, 32),
            "normal_map_count": 4,
            "visualization_z_max": 6.0,
        }
        history = [{"epoch": 0}, {"epoch": 1}]
        with tempfile.TemporaryDirectory() as directory:
            source_path = Path(directory) / "best.pt"
            output_path = Path(directory) / "best_contextual_heads.pt"
            torch.save(source, source_path)
            source_hash = training.file_sha256(source_path)

            training.write_contextual_r2_checkpoint(
                source_path=source_path,
                output_path=output_path,
                r2=r2,
                history=history,
            )

            saved = torch.load(output_path, map_location="cpu", weights_only=False)
            self.assertEqual(training.file_sha256(source_path), source_hash)

        self.assertNotIn("optimizer", saved)
        self.assertNotIn("scaler", saved)
        self.assertEqual(saved["checkpoint_role"], "inference_contextual_r2_heads")
        self.assertEqual(saved["r2_head_calibration"]["epochs"], 1)
        for key, expected in r2.state_dict().items():
            torch.testing.assert_close(saved["r2"][key], expected.cpu())


class ContextualR2CliTests(unittest.TestCase):
    def test_v2_defaults_to_fifty_terminal_head_epochs(self) -> None:
        with mock.patch(
            "sys.argv",
            [
                "train_mudenet_logical.py",
                "--smoke-test",
                "--teacher-arch",
                "ResNet-18V2",
            ],
        ):
            args = training.parse_args()

        self.assertEqual(args.r2_head_calibration_epochs, 50)

    def test_non_v2_defaults_to_no_terminal_head_epochs(self) -> None:
        with mock.patch(
            "sys.argv",
            [
                "train_mudenet_logical.py",
                "--smoke-test",
                "--teacher-arch",
                "ResNet-18",
            ],
        ):
            args = training.parse_args()

        self.assertEqual(args.r2_head_calibration_epochs, 0)


class DenseTransposeDecoderV4Tests(unittest.TestCase):
    def test_all_spatial_stages_are_dense(self) -> None:
        decoder = training.TransposeDecoderV4(
            latent_dim=32,
            output_spec=training.FeatureSpec(channels=128, height=128, width=128),
        )
        convolutions = [
            layer for layer in decoder.network if isinstance(layer, nn.ConvTranspose2d)
        ]

        self.assertEqual(decoder.stage_channels, (32, 32, 32, 64, 64, 128))
        self.assertEqual(len(convolutions), 6)
        self.assertEqual([layer.groups for layer in convolutions], [1] * 6)

    def test_dense_decoder_generates_target_extent_natively(self) -> None:
        decoder = training.TransposeDecoderV4(
            latent_dim=4,
            output_spec=training.FeatureSpec(channels=8, height=8, width=8),
        )
        native_outputs: list[torch.Tensor] = []
        hook = decoder.network.register_forward_hook(
            lambda _module, _inputs, output: native_outputs.append(output)
        )
        try:
            output = decoder(torch.zeros(1, 4, 1, 1))
        finally:
            hook.remove()

        self.assertEqual(tuple(native_outputs[0].shape), (1, 8, 8, 8))
        self.assertEqual(tuple(output.shape), (1, 8, 8, 8))
        self.assertTrue(
            all(
                layer.groups == 1
                for layer in decoder.network
                if isinstance(layer, nn.ConvTranspose2d)
            )
        )


class ExclusiveNonDilutableLossTests(unittest.TestCase):
    def test_each_location_contributes_to_exactly_one_term(self) -> None:
        spatial_errors = torch.tensor(
            [[[1.0, 2.0, 3.0, 10.0]], [[4.0, 5.0, 6.0, 9.0]]]
        )
        prediction = spatial_errors.sqrt().unsqueeze(1).requires_grad_()
        loss = training.non_dilutable_reconstruction_loss(
            prediction,
            torch.zeros_like(prediction),
            topk_fraction=0.25,
            mean_weight=1.0,
            global_worst_weight=1.0,
            topk_weight=1.0,
            per_group_worst_weight=1.0,
        )
        loss.backward()
        coefficients = prediction.grad.squeeze(1) / (2.0 * prediction.detach().squeeze(1))

        expected_coefficients = torch.tensor(
            [[[1.0 / 3.0, 1.0 / 3.0, 0.5, 1.0]],
             [[1.0 / 3.0, 0.5, 0.5, 0.5]]]
        )
        expected_loss = torch.tensor(10.0 + 6.0 + 5.5 + 7.0 / 3.0)
        torch.testing.assert_close(loss.detach(), expected_loss)
        torch.testing.assert_close(coefficients, expected_coefficients)

    def test_mean_only_uses_every_location(self) -> None:
        prediction = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]])
        loss = training.non_dilutable_reconstruction_loss(
            prediction,
            torch.zeros_like(prediction),
            topk_fraction=0.25,
            mean_weight=1.0,
            global_worst_weight=0.0,
            topk_weight=0.0,
            per_group_worst_weight=0.0,
        )
        torch.testing.assert_close(loss, prediction.square().mean())

    def test_tiny_maps_remain_finite(self) -> None:
        prediction = torch.tensor([[[[2.0]]]], requires_grad=True)
        loss = training.non_dilutable_reconstruction_loss(
            prediction,
            torch.zeros_like(prediction),
            topk_fraction=0.05,
            mean_weight=1.0,
            global_worst_weight=0.05,
            topk_weight=0.25,
            per_group_worst_weight=0.05,
        )
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(prediction.grad).all())


class GroupedCheckpointMigrationTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        self.specs = small_specs()
        self.args = small_model_args()

    def test_grouped_weights_expand_block_diagonally(self) -> None:
        autoencoder, _ = training.create_logical_models(
            self.args, self.specs, torch.device("cpu")
        )
        dense_state = dict(autoencoder.state_dict())
        grouped_state, expected_dense = legacy_grouped_state(dense_state)
        expected_state = dict(dense_state)
        expected_state.update(expected_dense)

        migrated, migrated_keys = training.migrate_grouped_decoder_state_dict(
            grouped_state,
            expected_state,
        )

        self.assertEqual(set(migrated_keys), set(expected_dense))
        for key, expected in expected_dense.items():
            torch.testing.assert_close(migrated[key], expected)
        autoencoder.load_state_dict(migrated)

    def test_unrelated_shape_mismatch_is_not_migrated(self) -> None:
        autoencoder, _ = training.create_logical_models(
            self.args, self.specs, torch.device("cpu")
        )
        state = dict(autoencoder.state_dict())
        encoder_key = next(
            key
            for key in state
            if key.startswith("encoder.") and key.endswith("weight")
        )
        state[encoder_key] = state[encoder_key][:-1].clone()

        migrated, migrated_keys = training.migrate_grouped_decoder_state_dict(
            state,
            autoencoder.state_dict(),
        )

        self.assertEqual(migrated_keys, ())
        with self.assertRaises(RuntimeError):
            autoencoder.load_state_dict(migrated)

    def test_migrated_resume_resets_optimizer_and_best_metric(self) -> None:
        source_a, source_r2 = training.create_logical_models(
            self.args, self.specs, torch.device("cpu")
        )
        grouped_state, _ = legacy_grouped_state(dict(source_a.state_dict()))
        source_optimizer = populated_optimizer((source_a, source_r2))
        checkpoint = {
            "epoch": 6,
            "autoencoder": grouped_state,
            "r2": source_r2.state_dict(),
            "optimizer": source_optimizer.state_dict(),
            "scaler": {},
            "feature_specs": [vars(spec) for spec in self.specs],
            "best_metric": 0.123,
            "loss_objective": training.LEGACY_OVERLAPPING_LOSS_OBJECTIVE,
            "configuration": checkpoint_configuration(),
        }

        destination_a, destination_r2 = training.create_logical_models(
            self.args, self.specs, torch.device("cpu")
        )
        destination_optimizer = torch.optim.Adam(
            list(destination_a.parameters()) + list(destination_r2.parameters()),
            lr=1e-3,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.pt"
            torch.save(checkpoint, path)
            start_epoch, best_metric = training.load_training_checkpoint(
                path,
                autoencoder=destination_a,
                r2=destination_r2,
                optimizer=destination_optimizer,
                scaler=scaler,
                specs=self.specs,
                loss_topk_fraction=0.05,
                loss_mean_weight=1.0,
                loss_global_worst_weight=0.05,
                loss_topk_weight=0.25,
                loss_per_group_worst_weight=0.05,
            )

        self.assertEqual(start_epoch, 7)
        self.assertTrue(math.isinf(best_metric))
        self.assertEqual(len(destination_optimizer.state), 0)

    def test_native_dense_resume_preserves_optimizer_state(self) -> None:
        source_a, source_r2 = training.create_logical_models(
            self.args, self.specs, torch.device("cpu")
        )
        source_optimizer = populated_optimizer((source_a, source_r2))
        checkpoint = {
            "epoch": 8,
            "autoencoder": source_a.state_dict(),
            "r2": source_r2.state_dict(),
            "optimizer": source_optimizer.state_dict(),
            "scaler": {},
            "feature_specs": [vars(spec) for spec in self.specs],
            "best_metric": 0.111,
            "loss_objective": training.LOSS_OBJECTIVE,
            "configuration": checkpoint_configuration(),
        }

        destination_a, destination_r2 = training.create_logical_models(
            self.args, self.specs, torch.device("cpu")
        )
        destination_optimizer = torch.optim.Adam(
            list(destination_a.parameters()) + list(destination_r2.parameters()),
            lr=1e-3,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "native.pt"
            torch.save(checkpoint, path)
            start_epoch, best_metric = training.load_training_checkpoint(
                path,
                autoencoder=destination_a,
                r2=destination_r2,
                optimizer=destination_optimizer,
                scaler=scaler,
                specs=self.specs,
                loss_topk_fraction=0.05,
                loss_mean_weight=1.0,
                loss_global_worst_weight=0.05,
                loss_topk_weight=0.25,
                loss_per_group_worst_weight=0.05,
            )

        self.assertEqual(start_epoch, 9)
        self.assertEqual(best_metric, 0.111)
        self.assertGreater(len(destination_optimizer.state), 0)

    def test_inference_uses_the_same_grouped_migration(self) -> None:
        source_a, source_r2 = training.create_logical_models(
            self.args, self.specs, torch.device("cpu")
        )
        grouped_state, expected_dense = legacy_grouped_state(dict(source_a.state_dict()))
        checkpoint = {
            "feature_specs": [vars(spec) for spec in self.specs],
            "autoencoder": grouped_state,
            "r2": source_r2.state_dict(),
            "configuration": checkpoint_configuration(),
            "normal_map_mean": torch.zeros(1, 1, 32, 32),
            "normal_map_std": torch.ones(1, 1, 32, 32),
            "normal_map_count": 3,
            "visualization_z_max": 6.0,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy_inference.pt"
            torch.save(checkpoint, path)
            loaded_a = inference.load_logical_models(path, torch.device("cpu"))[0]

        loaded_state = loaded_a.state_dict()
        for key, expected in expected_dense.items():
            torch.testing.assert_close(loaded_state[key], expected)


if __name__ == "__main__":
    unittest.main()
