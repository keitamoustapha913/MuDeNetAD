from __future__ import annotations

import argparse
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import torch
from torch import nn

import inference_mudenet_logical as inference
import train_mudenet_logical as training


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
