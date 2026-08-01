from __future__ import annotations

import argparse
import math
from pathlib import Path
import tempfile
import unittest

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
    }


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
