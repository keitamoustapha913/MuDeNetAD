#!/usr/bin/env python3
"""Run logical MuDeNet inference and save anomaly heat-map visualizations.

The checkpoint must be produced by ``train_mudenet_logical.py`` and contain
the trained asymmetric autoencoder, R2 network, feature specifications, and
training configuration. Inference does not require the frozen teacher because
the logical anomaly map uses only the trained A-R2 pair. Every displayed map
uses the checkpoint's spatial normal-training mean/std and fixed z-score range;
raw anomaly scores remain available separately.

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
import math
from pathlib import Path
from typing import Any, Mapping

import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from tqdm import tqdm

from train_mudenet_logical import (
    GLOBAL_LATENT_AUTOENCODER_ARCHITECTURE,
    IMAGE_EXTENSIONS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    AsymmetricLogicalAutoencoder,
    FeatureSpec,
    LogicalReconstructionNetR2,
    create_logical_models,
    load_autoencoder_checkpoint_state,
    load_r2_checkpoint_state,
    logical_anomaly_map,
    normal_statistics_from_checkpoint,
    standardize_anomaly_map,
    standardized_map_for_display,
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


METRICS_NEGATIVE_FOLDER = "good"
METRICS_ANOMALY_FOLDERS = (
    "logical_anomalies",
    "structural_anomalies",
)
METRICS_SCORE_FIELDS = (
    ("mean", "mean_score"),
    ("maximum", "max_score"),
    ("p95", "p95_score"),
)


def _finite_metric_scores(
    rows: list[Mapping[str, Any]],
    score_field: str,
) -> list[float]:
    try:
        scores = [float(row[score_field]) for row in rows]
    except KeyError as error:
        raise KeyError(f"Every score row must contain {score_field!r}.") from error
    if not all(math.isfinite(score) for score in scores):
        raise ValueError(
            f"Cannot calculate metrics from non-finite {score_field} values."
        )
    return scores


def calculate_metrics_report(
    rows: list[Mapping[str, Any]],
) -> dict[str, Any]:
    """Calculate binary AUROC tasks from immediate parent-folder labels.

    ``good`` is the negative class for both tasks. ``logical_anomalies`` and
    ``structural_anomalies`` are evaluated independently as positive classes,
    so the other anomaly category never enters a task's AUROC calculation.
    """
    categorized: dict[str, list[Mapping[str, Any]]] = {
        METRICS_NEGATIVE_FOLDER: [],
        **{folder: [] for folder in METRICS_ANOMALY_FOLDERS},
    }
    ignored_images = 0
    for row in rows:
        try:
            category = Path(str(row["image"])).parent.name
        except KeyError as error:
            raise KeyError("Every score row must contain an image path.") from error
        if category in categorized:
            categorized[category].append(row)
        else:
            ignored_images += 1

    good_rows = categorized[METRICS_NEGATIVE_FOLDER]
    if not good_rows:
        raise ValueError(
            "AUROC metrics require at least one image whose immediate parent "
            f"folder is {METRICS_NEGATIVE_FOLDER!r}."
        )

    class_score_means: dict[str, Any] = {}
    for category, category_rows in categorized.items():
        if not category_rows:
            raise ValueError(
                "AUROC metrics require at least one image whose immediate "
                f"parent folder is {category!r}."
            )
        score_means: dict[str, float] = {}
        for report_name, score_field in METRICS_SCORE_FIELDS:
            values = _finite_metric_scores(category_rows, score_field)
            score_means[report_name] = sum(values) / len(values)
        class_score_means[category] = {
            "images": len(category_rows),
            "scores": score_means,
        }

    tasks: dict[str, Any] = {}
    for anomaly_folder in METRICS_ANOMALY_FOLDERS:
        anomaly_rows = categorized[anomaly_folder]
        selected_rows = [*good_rows, *anomaly_rows]
        labels = [0] * len(good_rows) + [1] * len(anomaly_rows)
        auroc: dict[str, float] = {}
        for report_name, score_field in METRICS_SCORE_FIELDS:
            scores = _finite_metric_scores(selected_rows, score_field)
            auroc[report_name] = float(roc_auc_score(labels, scores))

        tasks[anomaly_folder] = {
            "negative_folder": METRICS_NEGATIVE_FOLDER,
            "positive_folder": anomaly_folder,
            "images": len(selected_rows),
            "good_images": len(good_rows),
            "anomaly_images": len(anomaly_rows),
            "auroc": auroc,
        }

    return {
        "label_source": "immediate_parent_folder",
        "score_source": "raw_anomaly_map",
        "total_images": len(rows),
        "ignored_images": ignored_images,
        "class_score_means": class_score_means,
        "tasks": tasks,
    }


def print_metrics_report(report: Mapping[str, Any]) -> None:
    """Print the saved AUROC report in a compact human-readable form."""
    print("AUROC metrics from raw anomaly scores (good = negative class):")
    tasks = report["tasks"]
    for anomaly_folder in METRICS_ANOMALY_FOLDERS:
        task = tasks[anomaly_folder]
        print(
            f"  {anomaly_folder}: {task['good_images']} good, "
            f"{task['anomaly_images']} anomalous"
        )
        for score_name, _ in METRICS_SCORE_FIELDS:
            print(f"    {score_name}: {task['auroc'][score_name]:.6f}")

    class_means = report["class_score_means"]
    print("Average raw image scores (lower is more normal):")
    print(
        f"  {'score':<10} {'good':>12} "
        f"{'logical':>12} {'structural':>12}"
    )
    for score_name, _ in METRICS_SCORE_FIELDS:
        print(
            f"  {score_name:<10} "
            f"{class_means['good']['scores'][score_name]:>12.6f} "
            f"{class_means['logical_anomalies']['scores'][score_name]:>12.6f} "
            f"{class_means['structural_anomalies']['scores'][score_name]:>12.6f}"
        )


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
) -> tuple[
    AsymmetricLogicalAutoencoder,
    LogicalReconstructionNetR2,
    int,
    Tensor,
    Tensor,
    int,
    float,
    bool,
]:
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
    stage_normalized = configuration.get("teacher_arch") == "ResNet-18V2"
    autoencoder_architecture = checkpoint.get(
        "autoencoder_architecture",
        GLOBAL_LATENT_AUTOENCODER_ARCHITECTURE,
    )
    model_args = argparse.Namespace(
        image_size=image_size,
        latent_dim=int(configuration.get("latent_dim", 32)),
        a_base_channels=int(configuration.get("a_base_channels", 32)),
        a_max_channels=int(configuration.get("a_max_channels", 256)),
        r2_width=int(configuration.get("r2_width", 128)),
        autoencoder_architecture=autoencoder_architecture,
    )
    autoencoder, r2 = create_logical_models(model_args, specs, device)
    migrated_keys = load_autoencoder_checkpoint_state(autoencoder, autoencoder_state)
    if migrated_keys:
        print(
            "Migrated legacy grouped decoder checkpoint for inference: "
            f"expanded {len(migrated_keys)} kernel(s) to dense block-diagonal weights."
        )
    migrated_r2_keys = load_r2_checkpoint_state(r2, r2_state)
    if migrated_r2_keys:
        print(
            "Migrated legacy linear R2 heads for inference: installed three "
            "zero-initialized contextual residual corrections."
        )
    autoencoder.eval()
    r2.eval()
    normal_mean, normal_std, normal_count, display_max = normal_statistics_from_checkpoint(
        checkpoint,
        expected_size=(image_size, image_size),
        device=device,
    )
    return (
        autoencoder,
        r2,
        image_size,
        normal_mean,
        normal_std,
        normal_count,
        display_max,
        stage_normalized,
    )


def colorize_anomaly_map(normalized_map: Tensor) -> Tensor:
    """Convert [0, 1] maps to RGB jet-style cold-to-hot maps."""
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


def denormalize_images(images: Tensor) -> Tensor:
    """Undo ImageNet normalization for image visualization."""
    mean = torch.tensor(IMAGENET_MEAN, device=images.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=images.device).view(1, 3, 1, 1)
    return (images * std + mean).clamp(0.0, 1.0)


def save_visualization(
    heat_map_path: Path,
    overlay_path: Path,
    normalized_map: Tensor,
    original_image: Tensor,
    overlay_alpha: float,
) -> None:
    """Save a color heat map and its overlay on the denormalized image."""
    color_map = colorize_anomaly_map(normalized_map.unsqueeze(0))[0]
    overlay = (
        overlay_alpha * original_image.clamp(0.0, 1.0)
        + (1.0 - overlay_alpha) * color_map
    ).clamp(0.0, 1.0)

    heat_map_path.parent.mkdir(parents=True, exist_ok=True)
    heat_map_image = color_map.mul(255).byte().permute(1, 2, 0).cpu().numpy()
    overlay_image = overlay.mul(255).byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(heat_map_image, mode="RGB").save(heat_map_path)
    Image.fromarray(overlay_image, mode="RGB").save(overlay_path)


def output_path_for(
    input_path: Path,
    input_root: Path,
    output_dir: Path,
    suffix: str,
) -> Path:
    if input_root.is_file():
        relative = Path(input_path.name)
    else:
        relative = input_path.relative_to(input_root)
    return output_dir / relative.parent / f"{relative.stem}{suffix}.png"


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
    (
        autoencoder,
        r2,
        image_size,
        normal_mean,
        normal_std,
        normal_count,
        display_max,
        stage_normalized,
    ) = load_logical_models(checkpoint_path, device)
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
        raw_heat_maps = logical_anomaly_map(
            autoencoder,
            r2,
            images,
            stage_normalized=stage_normalized,
        )
        z_heat_maps = standardize_anomaly_map(raw_heat_maps, normal_mean, normal_std)
        display_heat_maps = standardized_map_for_display(
            z_heat_maps,
            display_max=display_max,
        )
        original_images = denormalize_images(images)
        for image_path, raw_heat_map, z_heat_map, display_map, original_image in zip(
            image_paths,
            raw_heat_maps,
            z_heat_maps,
            display_heat_maps,
            original_images,
        ):
            raw_heat_map = raw_heat_map.squeeze(0)
            z_heat_map = z_heat_map.squeeze(0)
            heat_map_path = output_path_for(
                Path(image_path), input_path, output_dir, "_heatmap"
            )
            overlay_path = output_path_for(
                Path(image_path), input_path, output_dir, "_overlay"
            )
            save_visualization(
                heat_map_path,
                overlay_path,
                display_map,
                original_image,
                args.overlay_alpha,
            )
            flat = raw_heat_map.detach().float().flatten()
            z_flat = z_heat_map.detach().float().flatten()
            rows.append(
                {
                    "image": image_path,
                    "heat_map": str(heat_map_path),
                    "overlay": str(overlay_path),
                    "mean_score": float(flat.mean()),
                    "max_score": float(flat.max()),
                    "p95_score": float(torch.quantile(flat, 0.95)),
                    "z_mean_score": float(z_flat.mean()),
                    "z_max_score": float(z_flat.max()),
                    "z_p95_score": float(torch.quantile(z_flat, 0.95)),
                }
            )

    with scores_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    metrics_report_path: Path | None = None
    if args.calculate_metrics_report:
        metrics_report = calculate_metrics_report(rows)
        metrics_report_path = output_dir / "metrics_report.json"
        with metrics_report_path.open("w", encoding="utf-8") as handle:
            json.dump(metrics_report, handle, indent=2)
        print_metrics_report(metrics_report)

    with (output_dir / "inference_configuration.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "checkpoint": str(checkpoint_path),
                "input": str(input_path),
                "output_dir": str(output_dir),
                "device": str(device),
                "image_size": image_size,
                "images": len(rows),
                "normalization": "spatial normal-training z-score",
                "normal_calibration_images": normal_count,
                "stage_normalized_anomaly_map": stage_normalized,
                "display_z_min": 0.0,
                "display_z_max": display_max,
                "overlay_alpha": args.overlay_alpha,
                "calculate_metrics_report": args.calculate_metrics_report,
                "metrics_report": (
                    str(metrics_report_path) if metrics_report_path is not None else None
                ),
            },
            handle,
            indent=2,
        )
    print(f"Saved {len(rows)} heat maps to {output_dir}")
    print(f"Scores: {scores_path}")
    if metrics_report_path is not None:
        print(f"Metrics report: {metrics_report_path}")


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
    parser.add_argument(
        "--calculate-metrics-report",
        action="store_true",
        help=(
            "Calculate mean, maximum, and P95 AUROC using immediate parent "
            "folders named good, logical_anomalies, and structural_anomalies; "
            "save metrics_report.json."
        ),
    )
    parser.add_argument(
        "--overlay-alpha",
        type=float,
        default=0.6,
        help="Original-image opacity in the saved overlay.",
    )
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive.")
    if args.num_workers < 0:
        parser.error("--num-workers must be non-negative.")
    if not 0.0 <= args.overlay_alpha <= 1.0:
        parser.error("--overlay-alpha must be between 0 and 1.")
    return args


def main() -> None:
    run_inference(parse_args())


if __name__ == "__main__":
    main()
