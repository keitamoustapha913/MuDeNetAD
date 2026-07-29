#!/usr/bin/env python3
"""Run logical MuDeNet inference and save anomaly heat-map previews.

The checkpoint must be produced by ``train_mudenet_logical.py`` and contain
the trained asymmetric autoencoder, R2 network, feature specifications, and
training configuration. Inference does not require the frozen teacher because
the logical anomaly map uses only the trained A-R2 pair.

Example:
    uv run python inference_mudenet_logical.py \
        --checkpoint runs/mudenet_logical/best.pt \
        --input /data/mvtec_loco/breakfast_box/test \
        --output-dir runs/mudenet_logical_inference
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Mapping

import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from tqdm import tqdm

from train_mudenet_logical import (
    IMAGE_EXTENSIONS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    AsymmetricLogicalAutoencoder,
    FeatureSpec,
    LogicalReconstructionNetR2,
    create_logical_models,
    logical_anomaly_map,
)


class InferenceImageDataset(Dataset[tuple[Tensor, str]]):
    def __init__(self, files: list[Path], image_size: int) -> None:
        self.files = files
        self.transform = transforms.Compose(
            [
                transforms.Resize(
                    (image_size, image_size),
                    interpolation=InterpolationMode.BILINEAR,
                ),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> tuple[Tensor, str]:
        path = self.files[index]
        try:
            with Image.open(path) as image:
                image = image.convert("RGB")
                return self.transform(image), str(path)
        except Exception as error:
            raise RuntimeError(f"Failed to load image: {path}") from error


def discover_images(input_path: Path) -> list[Path]:
    input_path = input_path.expanduser().resolve()
    if input_path.is_file():
        if input_path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image extension: {input_path.suffix}")
        return [input_path]
    if not input_path.is_dir():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    files = sorted(
        path
        for path in input_path.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not files:
        raise FileNotFoundError(f"No supported images found under {input_path}")
    return files


def configuration_mapping(checkpoint: Mapping[str, Any]) -> Mapping[str, Any]:
    configuration = checkpoint.get("configuration", checkpoint.get("args", {}))
    if isinstance(configuration, argparse.Namespace):
        return vars(configuration)
    if isinstance(configuration, Mapping):
        return configuration
    return {}


def load_logical_models(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[AsymmetricLogicalAutoencoder, LogicalReconstructionNetR2, int]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, Mapping):
        raise TypeError("The checkpoint must contain a mapping.")

    try:
        specs = tuple(FeatureSpec(**item) for item in checkpoint["feature_specs"])
        autoencoder_state = checkpoint["autoencoder"]
        r2_state = checkpoint["r2"]
    except KeyError as error:
        raise KeyError(
            "The checkpoint must contain feature_specs, autoencoder, and r2 entries."
        ) from error

    configuration = configuration_mapping(checkpoint)
    image_size = int(configuration.get("image_size", max(spec.height for spec in specs) * 2))
    model_args = argparse.Namespace(
        image_size=image_size,
        latent_dim=int(configuration.get("latent_dim", 32)),
        a_base_channels=int(configuration.get("a_base_channels", 32)),
        a_max_channels=int(configuration.get("a_max_channels", 256)),
        r2_width=int(configuration.get("r2_width", 128)),
    )
    autoencoder, r2 = create_logical_models(model_args, specs, device)
    autoencoder.load_state_dict(autoencoder_state)
    r2.load_state_dict(r2_state)
    autoencoder.eval()
    r2.eval()
    return autoencoder, r2, image_size


def save_heat_map_png(path: Path, heat_map: Tensor) -> None:
    heat_map = torch.nan_to_num(heat_map.detach().float().cpu(), nan=0.0, posinf=0.0, neginf=0.0)
    minimum = heat_map.min()
    maximum = heat_map.max()
    if maximum > minimum:
        heat_map = (heat_map - minimum) / (maximum - minimum)
    else:
        heat_map = torch.zeros_like(heat_map)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(heat_map.mul(255).clamp(0, 255).byte().numpy(), mode="L").save(path)


def output_path_for(input_path: Path, input_root: Path, output_dir: Path) -> Path:
    if input_root.is_file():
        relative = Path(input_path.name)
    else:
        relative = input_path.relative_to(input_root)
    return output_dir / relative.parent / f"{relative.stem}_heatmap.png"


def run_inference(args: argparse.Namespace) -> None:
    input_path = args.input.expanduser().resolve()
    checkpoint_path = args.checkpoint.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    files = discover_images(input_path)
    autoencoder, r2, image_size = load_logical_models(checkpoint_path, device)
    dataset = InferenceImageDataset(files, image_size)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    scores_path = output_dir / "scores.csv"
    rows: list[dict[str, Any]] = []
    for images, image_paths in tqdm(loader, desc="inference"):
        images = images.to(device, non_blocking=True)
        heat_maps = logical_anomaly_map(autoencoder, r2, images)
        for image_path, heat_map in zip(image_paths, heat_maps):
            heat_map = heat_map.squeeze(0)
            output_path = output_path_for(Path(image_path), input_path, output_dir)
            save_heat_map_png(output_path, heat_map)
            flat = heat_map.detach().float().flatten()
            rows.append(
                {
                    "image": image_path,
                    "heat_map": str(output_path),
                    "mean_score": float(flat.mean()),
                    "max_score": float(flat.max()),
                    "p95_score": float(torch.quantile(flat, 0.95)),
                }
            )

    with scores_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with (output_dir / "inference_configuration.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "checkpoint": str(checkpoint_path),
                "input": str(input_path),
                "output_dir": str(output_dir),
                "device": str(device),
                "image_size": image_size,
                "images": len(rows),
            },
            handle,
            indent=2,
        )
    print(f"Saved {len(rows)} heat maps to {output_dir}")
    print(f"Scores: {scores_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run MuDeNet logical A-R2 inference.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/mudenet_logical_inference"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive.")
    if args.num_workers < 0:
        parser.error("--num-workers must be non-negative.")
    return args


def main() -> None:
    run_inference(parse_args())


if __name__ == "__main__":
    main()
