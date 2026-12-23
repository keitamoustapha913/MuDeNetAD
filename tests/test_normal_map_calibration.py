from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
import unittest

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import train_mudenet_logical as training
import inference_mudenet_logical as inference


class EchoAutoencoder(nn.Module):
    def forward(self, images: torch.Tensor):
        feature = images[:, :1]
        return feature, feature, feature


class ZeroReconstruction(nn.Module):
    def forward(self, images: torch.Tensor):
        feature = torch.zeros_like(images[:, :1])
        return feature, feature, feature


def calibration_loader(batch_size: int) -> DataLoader:
    images = torch.zeros(2, 3, 2, 2)
    images[0, 0] = torch.tensor([[0.10, 0.20], [0.30, 0.40]])
    images[1, 0] = torch.tensor([[0.30, 0.40], [0.50, 0.60]])
    return DataLoader(TensorDataset(images), batch_size=batch_size, shuffle=False)


class NormalMapCalibrationTests(unittest.TestCase):
    def test_calibration_loader_uses_unaugmented_training_split(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            data_root = Path(directory)
            good = data_root / "train" / "good"
            good.mkdir(parents=True)
            for index in range(4):
                Image.new(
                    "RGB",
                    (8, 8),
                    color=(20 * index, 40 * index, 60 * index),
                ).save(good / f"{index}.png")
            args = argparse.Namespace(
                data_root=data_root,
                validation_fraction=0.25,
                seed=42,
                image_size=32,
                batch_size=2,
                num_workers=0,
            )

            loader = training.build_normal_calibration_loader(args)
            first_pass = torch.cat(list(loader))
            second_pass = torch.cat(list(loader))

            self.assertEqual(len(loader.dataset), 3)
            torch.testing.assert_close(first_pass, second_pass)

    def test_spatial_statistics_use_population_std_and_all_normal_images(self) -> None:
        mean, std, count = training.calculate_normal_map_statistics(
            EchoAutoencoder(),
            ZeroReconstruction(),
            calibration_loader(batch_size=1),
            device=torch.device("cpu"),
            output_size=(2, 2),
        )

        expected_mean = torch.tensor([[[[0.20, 0.30], [0.40, 0.50]]]])
        expected_std = torch.full((1, 1, 2, 2), 0.10)
        self.assertEqual(count, 2)
        torch.testing.assert_close(mean, expected_mean)
        torch.testing.assert_close(std, expected_std)

    def test_spatial_statistics_are_batch_partition_invariant(self) -> None:
        first = training.calculate_normal_map_statistics(
            EchoAutoencoder(),
            ZeroReconstruction(),
            calibration_loader(batch_size=1),
            device=torch.device("cpu"),
            output_size=(2, 2),
        )
        second = training.calculate_normal_map_statistics(
            EchoAutoencoder(),
            ZeroReconstruction(),
            calibration_loader(batch_size=2),
            device=torch.device("cpu"),
            output_size=(2, 2),
        )

        self.assertEqual(first[2], second[2])
        torch.testing.assert_close(first[0], second[0])
        torch.testing.assert_close(first[1], second[1])

    def test_standardized_display_uses_shared_fixed_ruler(self) -> None:
        normal_mean = torch.full((1, 1, 1, 1), 0.10)
        normal_std = torch.full((1, 1, 1, 1), 0.10)
        raw_maps = torch.tensor([[[[0.22]]], [[[0.70]]], [[[0.05]]]])

        z_maps = training.standardize_anomaly_map(raw_maps, normal_mean, normal_std)
        display = training.standardized_map_for_display(z_maps, display_max=6.0)

        torch.testing.assert_close(z_maps.flatten(), torch.tensor([1.2, 6.0, -0.5]))
        torch.testing.assert_close(display.flatten(), torch.tensor([0.2, 1.0, 0.0]))

    def test_checkpoint_calibration_validation(self) -> None:
        checkpoint = {
            "normal_map_mean": torch.zeros(1, 1, 2, 2),
            "normal_map_std": torch.ones(1, 1, 2, 2),
            "normal_map_count": 7,
            "visualization_z_max": 6.0,
        }
        mean, std, count, display_max = training.normal_statistics_from_checkpoint(
            checkpoint,
            expected_size=(2, 2),
            device=torch.device("cpu"),
        )
        self.assertEqual(tuple(mean.shape), (1, 1, 2, 2))
        self.assertEqual(tuple(std.shape), (1, 1, 2, 2))
        self.assertEqual(count, 7)
        self.assertEqual(display_max, 6.0)

        with self.assertRaisesRegex(KeyError, "normal-map calibration"):
            training.normal_statistics_from_checkpoint(
                {}, expected_size=(2, 2), device=torch.device("cpu")
            )
        bad = dict(checkpoint)
        bad["normal_map_std"] = -torch.ones(1, 1, 2, 2)
        with self.assertRaisesRegex(ValueError, "non-negative"):
            training.normal_statistics_from_checkpoint(
                bad, expected_size=(2, 2), device=torch.device("cpu")
            )
        malformed = dict(checkpoint)
        malformed["normal_map_mean"] = torch.zeros(1, 1, 3, 3)
        with self.assertRaisesRegex(ValueError, "incompatible shape"):
            training.normal_statistics_from_checkpoint(
                malformed, expected_size=(2, 2), device=torch.device("cpu")
            )
        non_finite = dict(checkpoint)
        non_finite["normal_map_mean"] = torch.full((1, 1, 2, 2), float("inf"))
        with self.assertRaisesRegex(ValueError, "finite"):
            training.normal_statistics_from_checkpoint(
                non_finite, expected_size=(2, 2), device=torch.device("cpu")
            )
        empty_population = dict(checkpoint)
        empty_population["normal_map_count"] = 0
        with self.assertRaisesRegex(ValueError, "count must be positive"):
            training.normal_statistics_from_checkpoint(
                empty_population, expected_size=(2, 2), device=torch.device("cpu")
            )
        invalid_display = dict(checkpoint)
        invalid_display["visualization_z_max"] = 0.0
        with self.assertRaisesRegex(ValueError, "maximum must be positive"):
            training.normal_statistics_from_checkpoint(
                invalid_display, expected_size=(2, 2), device=torch.device("cpu")
            )

    def test_checkpoint_writer_persists_the_spatial_ruler(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "best.pt"
            torch.save({"sentinel": "preserved"}, checkpoint_path)
            mean = torch.full((1, 1, 2, 2), 0.25)
            std = torch.full((1, 1, 2, 2), 0.05)

            training.write_normal_statistics_to_checkpoint(
                checkpoint_path,
                normal_mean=mean,
                normal_std=std,
                count=11,
                display_max=6.0,
            )

            checkpoint = torch.load(checkpoint_path, weights_only=False)
            loaded = training.normal_statistics_from_checkpoint(
                checkpoint,
                expected_size=(2, 2),
                device=torch.device("cpu"),
            )
            self.assertEqual(checkpoint["sentinel"], "preserved")
            torch.testing.assert_close(loaded[0], mean)
            torch.testing.assert_close(loaded[1], std)
            self.assertEqual(loaded[2:], (11, 6.0))
            self.assertFalse(checkpoint_path.with_suffix(".pt.tmp").exists())

    def test_inference_loader_requires_checkpoint_calibration(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "model.pt"
            specs = (
                training.FeatureSpec(channels=8, height=16, width=16),
                training.FeatureSpec(channels=8, height=8, width=8),
                training.FeatureSpec(channels=8, height=4, width=4),
            )
            model_args = argparse.Namespace(
                image_size=32,
                latent_dim=8,
                a_base_channels=4,
                a_max_channels=16,
                r2_width=4,
            )
            autoencoder, r2 = training.create_logical_models(
                model_args, specs, torch.device("cpu")
            )
            checkpoint = {
                "feature_specs": [vars(spec) for spec in specs],
                "autoencoder": autoencoder.state_dict(),
                "r2": r2.state_dict(),
                "configuration": vars(model_args),
            }
            torch.save(checkpoint, checkpoint_path)

            with self.assertRaisesRegex(KeyError, "normal-map calibration"):
                inference.load_logical_models(checkpoint_path, torch.device("cpu"))

            checkpoint.update(
                {
                    "normal_map_mean": torch.zeros(1, 1, 32, 32),
                    "normal_map_std": torch.ones(1, 1, 32, 32),
                    "normal_map_count": 13,
                    "visualization_z_max": 6.0,
                }
            )
            torch.save(checkpoint, checkpoint_path)
            loaded = inference.load_logical_models(checkpoint_path, torch.device("cpu"))
            self.assertEqual(len(loaded), 8)
            self.assertEqual(loaded[2], 32)
            self.assertEqual(tuple(loaded[3].shape), (1, 1, 32, 32))
            self.assertEqual(tuple(loaded[4].shape), (1, 1, 32, 32))
            self.assertEqual(loaded[5:], (13, 6.0, False))

    def test_validation_metadata_records_the_fixed_ruler(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            training.save_validation_visualization(
                output_dir=output_dir,
                epoch=10,
                display_map=torch.full((1, 2, 2), 0.25),
                raw_map=torch.full((1, 2, 2), 0.20),
                z_map=torch.full((1, 2, 2), 1.50),
                image=torch.zeros(3, 2, 2),
                normal_mean=torch.full((1, 1, 2, 2), 0.10),
                normal_std=torch.full((1, 1, 2, 2), 0.05),
                calibration_count=9,
                validation_evaluated_count=4,
                validation_population_count=4,
                display_max=6.0,
                validation_image_id="fixed-image-sha256",
            )

            metadata_path = output_dir / "heat_maps" / "epoch_010_calibration.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.assertEqual(metadata["normal_images"], 9)
            self.assertEqual(metadata["validation_images_evaluated"], 4)
            self.assertEqual(metadata["validation_population_images"], 4)
            self.assertEqual(metadata["validation_images_visualized"], 1)
            self.assertEqual(metadata["display_z_min"], 0.0)
            self.assertEqual(metadata["display_z_max"], 6.0)
            self.assertEqual(metadata["validation_image_id"], "fixed-image-sha256")
            self.assertEqual(metadata["normalization"], "spatial normal-training z-score")

    def test_visualization_schedule_uses_one_based_epochs(self) -> None:
        selected = [
            epoch
            for epoch in range(1, 26)
            if training.should_visualize(epoch, vis_every=10)
        ]
        self.assertEqual(selected, [10, 20])
        self.assertFalse(training.should_visualize(10, vis_every=0))


if __name__ == "__main__":
    unittest.main()
