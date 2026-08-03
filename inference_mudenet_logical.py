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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import label as connected_components
from sklearn.metrics import average_precision_score, roc_auc_score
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
LOCALIZATION_MAX_FALSE_POSITIVE_RATE = 0.30
LOCALIZATION_FPR_POINTS = 301
VISUAL_ANOMALY_THRESHOLD = 0.625


@dataclass(frozen=True)
class LocalizationSample:
    """One raw anomaly map and its aligned binary evaluation mask."""

    category: str
    anomaly_map: np.ndarray
    ground_truth: np.ndarray


@dataclass(frozen=True)
class GroundTruthAnnotation:
    """One exported mask and the number of source regions merged into it."""

    mask_path: Path
    source_mask_count: int


@dataclass(frozen=True)
class VisualLocalizationCounts:
    """Confusion counts for one yellow-to-red display map."""

    category: str
    image_id: str
    source_mask_count: int
    true_positive: int
    false_positive: int
    false_negative: int
    true_negative: int


GroundTruthIndex = dict[tuple[str, str], GroundTruthAnnotation]


def load_ground_truth_manifest(ground_truth_dir: Path) -> GroundTruthIndex:
    """Load exported anomaly-mask paths keyed by class and image stem."""
    ground_truth_dir = ground_truth_dir.expanduser().resolve()
    manifest_path = ground_truth_dir / "annotation_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            "Ground-truth localization metrics require the exported manifest: "
            f"{manifest_path}"
        )
    with manifest_path.open(encoding="utf-8") as handle:
        rows = json.load(handle)
    if not isinstance(rows, list):
        raise TypeError(f"Ground-truth manifest must contain a list: {manifest_path}")

    index: GroundTruthIndex = {}
    for row_number, row in enumerate(rows, start=1):
        if not isinstance(row, Mapping):
            raise TypeError(f"Ground-truth manifest row {row_number} is not an object.")
        try:
            category = str(row["class"])
            image_id = str(row["image_id"])
            relative_mask = Path(str(row["merged_mask"]))
            source_masks = row["ground_truth_source_masks"]
        except KeyError as error:
            raise KeyError(
                f"Ground-truth manifest row {row_number} is missing {error.args[0]!r}."
            ) from error
        if category not in METRICS_ANOMALY_FOLDERS:
            raise ValueError(
                f"Unsupported ground-truth class {category!r} in row {row_number}."
            )
        if not image_id:
            raise ValueError(f"Ground-truth manifest row {row_number} has no image_id.")
        if not isinstance(source_masks, list) or not source_masks:
            raise ValueError(
                f"Ground-truth manifest row {row_number} has no source masks."
            )
        mask_path = (ground_truth_dir / relative_mask).resolve()
        if not mask_path.is_relative_to(ground_truth_dir):
            raise ValueError(
                f"Ground-truth mask escapes the export directory: {relative_mask}"
            )
        if not mask_path.is_file():
            raise FileNotFoundError(f"Ground-truth mask does not exist: {mask_path}")
        key = (category, image_id)
        if key in index:
            raise ValueError(
                f"Duplicate ground-truth manifest entry for {category}/{image_id}."
            )
        index[key] = GroundTruthAnnotation(
            mask_path=mask_path,
            source_mask_count=len(source_masks),
        )
    return index


def ground_truth_mask_for_image(
    image_path: Path,
    category: str,
    target_size: tuple[int, int],
    ground_truth_index: Mapping[tuple[str, str], Path],
) -> np.ndarray:
    """Return a binary mask aligned with an anomaly map's ``(height, width)``."""
    if category == METRICS_NEGATIVE_FOLDER:
        return np.zeros(target_size, dtype=bool)
    key = (category, image_path.stem)
    try:
        annotation = ground_truth_index[key]
    except KeyError as error:
        raise FileNotFoundError(
            "No exported ground-truth mask for "
            f"{category}/{image_path.stem} in annotation_manifest.json."
        ) from error
    height, width = target_size
    if height <= 0 or width <= 0:
        raise ValueError(f"Ground-truth target size must be positive: {target_size}")
    with Image.open(annotation.mask_path) as image:
        mask = image.convert("L").resize(
            (width, height),
            resample=Image.Resampling.NEAREST,
        )
        return np.asarray(mask, dtype=np.uint8) > 0


def ground_truth_source_mask_count(
    image_path: Path,
    category: str,
    ground_truth_index: Mapping[tuple[str, str], GroundTruthAnnotation],
) -> int:
    """Return how many source masks were merged for one anomaly image."""
    if category == METRICS_NEGATIVE_FOLDER:
        return 0
    key = (category, image_path.stem)
    try:
        return ground_truth_index[key].source_mask_count
    except KeyError as error:
        raise FileNotFoundError(
            "No exported ground-truth annotation for "
            f"{category}/{image_path.stem} in annotation_manifest.json."
        ) from error


def _validated_localization_sample(sample: LocalizationSample) -> LocalizationSample:
    anomaly_map = np.asarray(sample.anomaly_map, dtype=np.float32)
    ground_truth = np.asarray(sample.ground_truth, dtype=bool)
    if anomaly_map.ndim != 2 or ground_truth.ndim != 2:
        raise ValueError("Localization maps and masks must both be two-dimensional.")
    if anomaly_map.shape != ground_truth.shape:
        raise ValueError(
            "Localization map/mask shape mismatch: "
            f"{anomaly_map.shape} != {ground_truth.shape}."
        )
    if not np.isfinite(anomaly_map).all():
        raise ValueError("Localization anomaly maps must contain only finite values.")
    return LocalizationSample(sample.category, anomaly_map, ground_truth)


def _connected_region_scores(
    anomaly_map: np.ndarray,
    ground_truth: np.ndarray,
) -> list[np.ndarray]:
    """Collect score arrays for deterministic 8-connected foreground regions."""
    components, region_count = connected_components(
        ground_truth,
        structure=np.ones((3, 3), dtype=np.uint8),
    )
    return [
        np.sort(anomaly_map[components == region_id])
        for region_id in range(1, int(region_count) + 1)
    ]


def _aupro_at_false_positive_rate(
    samples: list[LocalizationSample],
    max_false_positive_rate: float = LOCALIZATION_MAX_FALSE_POSITIVE_RATE,
) -> tuple[float, int]:
    """Calculate region-overlap AUC using thresholds constrained by normal pixels."""
    negative_chunks: list[np.ndarray] = []
    region_scores: list[np.ndarray] = []
    for sample in samples:
        negative_chunks.append(sample.anomaly_map[~sample.ground_truth])
        if sample.category == METRICS_NEGATIVE_FOLDER:
            continue
        region_scores.extend(
            _connected_region_scores(sample.anomaly_map, sample.ground_truth)
        )
    if not region_scores:
        raise ValueError("AUPRO requires at least one connected anomaly region.")
    negative_scores = np.sort(np.concatenate(negative_chunks))
    if negative_scores.size == 0:
        raise ValueError("AUPRO requires at least one background pixel.")

    target_fprs = np.linspace(
        0.0,
        max_false_positive_rate,
        LOCALIZATION_FPR_POINTS,
    )
    curve: dict[float, float] = {}
    negative_count = negative_scores.size
    for target_fpr in target_fprs:
        allowed_false_positives = int(math.floor(target_fpr * negative_count))
        if allowed_false_positives == 0:
            threshold = float(negative_scores[-1])
        else:
            boundary_index = max(0, negative_count - allowed_false_positives - 1)
            threshold = float(negative_scores[boundary_index])
        false_positives = negative_count - int(
            np.searchsorted(negative_scores, threshold, side="right")
        )
        actual_fpr = false_positives / negative_count
        overlaps = [
            (scores.size - int(np.searchsorted(scores, threshold, side="right")))
            / scores.size
            for scores in region_scores
        ]
        pro = float(np.mean(overlaps))
        curve[actual_fpr] = max(curve.get(actual_fpr, 0.0), pro)

    fprs = np.asarray(sorted(curve), dtype=np.float64)
    pros = np.asarray([curve[fpr] for fpr in fprs], dtype=np.float64)
    if fprs[0] > 0.0:
        fprs = np.insert(fprs, 0, 0.0)
        pros = np.insert(pros, 0, 0.0)
    if fprs[-1] < max_false_positive_rate:
        fprs = np.append(fprs, max_false_positive_rate)
        pros = np.append(pros, pros[-1])
    area = float(np.trapezoid(pros, fprs) / max_false_positive_rate)
    return min(max(area, 0.0), 1.0), len(region_scores)


def calculate_localization_report(
    samples: list[LocalizationSample],
    score_source: str = "native_raw_anomaly_map_before_display_resize",
) -> dict[str, Any]:
    """Calculate pooled pixel and connected-region localization metrics."""
    categorized: dict[str, list[LocalizationSample]] = {
        METRICS_NEGATIVE_FOLDER: [],
        **{folder: [] for folder in METRICS_ANOMALY_FOLDERS},
    }
    for original_sample in samples:
        sample = _validated_localization_sample(original_sample)
        if sample.category in categorized:
            categorized[sample.category].append(sample)

    good_samples = categorized[METRICS_NEGATIVE_FOLDER]
    if not good_samples:
        raise ValueError("Localization metrics require at least one good image.")
    for sample in good_samples:
        if sample.ground_truth.any():
            raise ValueError("Good-image localization masks must contain no foreground.")

    tasks: dict[str, Any] = {}
    for anomaly_folder in METRICS_ANOMALY_FOLDERS:
        anomaly_samples = categorized[anomaly_folder]
        if not anomaly_samples:
            raise ValueError(
                f"Localization metrics require at least one {anomaly_folder} image."
            )
        if any(not sample.ground_truth.any() for sample in anomaly_samples):
            raise ValueError(
                f"Every {anomaly_folder} mask must contain foreground pixels."
            )
        selected_samples = [*good_samples, *anomaly_samples]
        flat_scores = np.concatenate(
            [sample.anomaly_map.reshape(-1) for sample in selected_samples]
        )
        flat_labels = np.concatenate(
            [sample.ground_truth.reshape(-1) for sample in selected_samples]
        )
        aupro, region_count = _aupro_at_false_positive_rate(selected_samples)
        tasks[anomaly_folder] = {
            "good_images": len(good_samples),
            "anomaly_images": len(anomaly_samples),
            "pixels": int(flat_labels.size),
            "foreground_pixels": int(flat_labels.sum()),
            "regions": region_count,
            "pixel_auroc": float(roc_auc_score(flat_labels, flat_scores)),
            "pixel_average_precision": float(
                average_precision_score(flat_labels, flat_scores)
            ),
            "aupro_0_30_fpr": aupro,
        }
    return {
        "score_source": score_source,
        "mask_foreground_rule": "pixel_value_greater_than_zero",
        "alignment": "ground_truth_resized_to_anomaly_map_with_nearest_neighbor",
        "aupro_max_false_positive_rate": LOCALIZATION_MAX_FALSE_POSITIVE_RATE,
        "tasks": tasks,
    }


def _overlap_metrics(
    true_positive: int,
    false_positive: int,
    false_negative: int,
) -> dict[str, float]:
    predicted = true_positive + false_positive
    actual = true_positive + false_negative
    return {
        "precision": true_positive / predicted if predicted else 0.0,
        "recall": true_positive / actual if actual else 0.0,
        "dice": (
            (2.0 * true_positive)
            / (2 * true_positive + false_positive + false_negative)
            if 2 * true_positive + false_positive + false_negative
            else 0.0
        ),
        "iou": (
            true_positive / (true_positive + false_positive + false_negative)
            if true_positive + false_positive + false_negative
            else 0.0
        ),
    }


def _summarize_visual_counts(
    rows: list[VisualLocalizationCounts],
) -> dict[str, Any]:
    if not rows:
        raise ValueError("Visual localization summary requires at least one image.")
    totals = {
        "true_positive": sum(row.true_positive for row in rows),
        "false_positive": sum(row.false_positive for row in rows),
        "false_negative": sum(row.false_negative for row in rows),
        "true_negative": sum(row.true_negative for row in rows),
    }
    pooled = _overlap_metrics(
        totals["true_positive"],
        totals["false_positive"],
        totals["false_negative"],
    )
    per_image_metrics = [
        _overlap_metrics(
            row.true_positive,
            row.false_positive,
            row.false_negative,
        )
        for row in rows
    ]
    macro = {
        name: float(np.mean([metrics[name] for metrics in per_image_metrics]))
        for name in ("precision", "recall", "dice", "iou")
    }
    return {
        "images": len(rows),
        "counts": totals,
        "pooled": pooled,
        "macro_per_image": macro,
    }


def calculate_visual_localization_report(
    rows: list[VisualLocalizationCounts],
) -> dict[str, Any]:
    """Measure exact yellow-to-red display overlap with exported masks."""
    categorized: dict[str, list[VisualLocalizationCounts]] = {
        METRICS_NEGATIVE_FOLDER: [],
        **{folder: [] for folder in METRICS_ANOMALY_FOLDERS},
    }
    for row in rows:
        if row.category in categorized:
            categorized[row.category].append(row)
        for count in (
            row.true_positive,
            row.false_positive,
            row.false_negative,
            row.true_negative,
        ):
            if count < 0:
                raise ValueError("Visual localization counts must be non-negative.")

    good_rows = categorized[METRICS_NEGATIVE_FOLDER]
    if not good_rows:
        raise ValueError("Visual localization requires at least one good image.")
    if any(row.true_positive or row.false_negative for row in good_rows):
        raise ValueError("Good images cannot contain ground-truth foreground pixels.")

    per_image: dict[str, Any] = {}
    tasks: dict[str, Any] = {}
    for anomaly_folder in METRICS_ANOMALY_FOLDERS:
        anomaly_rows = categorized[anomaly_folder]
        if not anomaly_rows:
            raise ValueError(
                f"Visual localization requires at least one {anomaly_folder} image."
            )
        if any(row.true_positive + row.false_negative == 0 for row in anomaly_rows):
            raise ValueError(
                f"Every {anomaly_folder} image must contain foreground pixels."
            )
        task_rows = [*good_rows, *anomaly_rows]
        task_summary = _summarize_visual_counts(task_rows)
        anomaly_summary = _summarize_visual_counts(anomaly_rows)
        task_summary.pop("macro_per_image")
        task_summary["good_images"] = len(good_rows)
        task_summary["anomaly_images"] = len(anomaly_rows)
        task_summary["macro_anomaly_images"] = anomaly_summary["macro_per_image"]

        subgroups: dict[str, Any] = {}
        for source_mask_count in sorted(
            {row.source_mask_count for row in anomaly_rows}
        ):
            subgroup_rows = [
                row
                for row in anomaly_rows
                if row.source_mask_count == source_mask_count
            ]
            subgroups[f"{source_mask_count}_source_masks"] = (
                _summarize_visual_counts(subgroup_rows)
            )
        task_summary["anomaly_subgroups"] = subgroups
        tasks[anomaly_folder] = task_summary

        for row in anomaly_rows:
            per_image[f"{row.category}/{row.image_id}"] = {
                "source_mask_count": row.source_mask_count,
                "counts": {
                    "true_positive": row.true_positive,
                    "false_positive": row.false_positive,
                    "false_negative": row.false_negative,
                    "true_negative": row.true_negative,
                },
                **_overlap_metrics(
                    row.true_positive,
                    row.false_positive,
                    row.false_negative,
                ),
            }

    return {
        "score_source": "saved_z_score_display_map_before_colorization",
        "anomaly_rule": (
            f"normalized_display_score_greater_than_or_equal_to_"
            f"{VISUAL_ANOMALY_THRESHOLD}"
        ),
        "color_range": "yellow_through_red",
        "metrics": ["precision", "recall", "dice", "iou"],
        "tasks": tasks,
        "per_image": per_image,
    }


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

    localization = report.get("localization")
    if localization is not None:
        visual = localization["yellow_to_red_visual_overlap"]
        print(
            "Yellow-to-red z-score localization "
            f"(display score >= {VISUAL_ANOMALY_THRESHOLD}):"
        )
        for anomaly_folder in METRICS_ANOMALY_FOLDERS:
            task = visual["tasks"][anomaly_folder]
            pooled = task["pooled"]
            macro = task["macro_anomaly_images"]
            print(
                f"  {anomaly_folder}: pooled Dice={pooled['dice']:.6f}, "
                f"IoU={pooled['iou']:.6f}; "
                f"macro Dice={macro['dice']:.6f}, IoU={macro['iou']:.6f}"
            )
            for subgroup_name, subgroup in task["anomaly_subgroups"].items():
                subgroup_macro = subgroup["macro_per_image"]
                print(
                    f"    {subgroup_name}: {subgroup['images']} images, "
                    f"Dice={subgroup_macro['dice']:.6f}, "
                    f"IoU={subgroup_macro['iou']:.6f}"
                )

        ranking = localization["display_ranking"]
        print("Continuous display-map ranking metrics:")
        for anomaly_folder in METRICS_ANOMALY_FOLDERS:
            task = ranking["tasks"][anomaly_folder]
            print(
                f"  {anomaly_folder}: pixel AUROC={task['pixel_auroc']:.6f}, "
                f"pixel AP={task['pixel_average_precision']:.6f}, "
                f"AUPRO@0.30={task['aupro_0_30_fpr']:.6f}"
            )


def resolve_ground_truth_dir(
    input_path: Path,
    configured_ground_truth_dir: Path | None,
) -> Path:
    """Resolve an explicit mask export or the sibling of a ``test`` directory."""
    if configured_ground_truth_dir is not None:
        ground_truth_dir = configured_ground_truth_dir.expanduser().resolve()
    elif input_path.is_dir():
        ground_truth_dir = input_path.parent / "ground_truth"
    else:
        raise ValueError(
            "--ground-truth-dir is required when localization metrics are "
            "calculated for a single input file."
        )
    if not ground_truth_dir.is_dir():
        raise FileNotFoundError(
            "Ground-truth directory does not exist. Export the masks or pass "
            f"--ground-truth-dir explicitly: {ground_truth_dir}"
        )
    return ground_truth_dir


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
    ground_truth_dir: Path | None = None
    ground_truth_index: GroundTruthIndex = {}
    if args.calculate_metrics_report:
        ground_truth_dir = resolve_ground_truth_dir(
            input_path,
            args.ground_truth_dir,
        )
        ground_truth_index = load_ground_truth_manifest(ground_truth_dir)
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
    first_decoder = autoencoder.decoders[0]
    localization_map_size = (
        int(first_decoder.output_spec.height),
        int(first_decoder.output_spec.width),
    )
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
    raw_localization_samples: list[LocalizationSample] = []
    display_localization_samples: list[LocalizationSample] = []
    visual_localization_counts: list[VisualLocalizationCounts] = []
    for images, image_paths in tqdm(loader, desc="inference"):
        images = images.to(device, non_blocking=True)
        native_raw_heat_maps = logical_anomaly_map(
            autoencoder,
            r2,
            images,
            output_size=localization_map_size,
            stage_normalized=stage_normalized,
        )
        raw_heat_maps = F.interpolate(
            native_raw_heat_maps,
            size=tuple(int(value) for value in images.shape[-2:]),
            mode="bilinear",
            align_corners=False,
        )
        z_heat_maps = standardize_anomaly_map(raw_heat_maps, normal_mean, normal_std)
        display_heat_maps = standardized_map_for_display(
            z_heat_maps,
            display_max=display_max,
        )
        native_display_heat_maps = F.interpolate(
            display_heat_maps,
            size=localization_map_size,
            mode="bilinear",
            align_corners=False,
        )
        original_images = denormalize_images(images)
        for (
            image_path,
            native_raw_heat_map,
            raw_heat_map,
            z_heat_map,
            display_map,
            native_display_map,
            original_image,
        ) in zip(
            image_paths,
            native_raw_heat_maps,
            raw_heat_maps,
            z_heat_maps,
            display_heat_maps,
            native_display_heat_maps,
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
            if args.calculate_metrics_report:
                category = Path(image_path).parent.name
                if category in {
                    METRICS_NEGATIVE_FOLDER,
                    *METRICS_ANOMALY_FOLDERS,
                }:
                    raw_anomaly_map = (
                        native_raw_heat_map.squeeze(0).detach().float().cpu().numpy()
                    )
                    display_anomaly_map = (
                        native_display_map.squeeze(0)
                        .detach()
                        .float()
                        .cpu()
                        .numpy()
                    )
                    native_ground_truth = ground_truth_mask_for_image(
                        Path(image_path),
                        category,
                        tuple(int(value) for value in raw_anomaly_map.shape),
                        ground_truth_index,
                    )
                    raw_localization_samples.append(
                        LocalizationSample(
                            category=category,
                            anomaly_map=raw_anomaly_map,
                            ground_truth=native_ground_truth,
                        )
                    )
                    display_localization_samples.append(
                        LocalizationSample(
                            category=category,
                            anomaly_map=display_anomaly_map,
                            ground_truth=native_ground_truth,
                        )
                    )

                    display_scores = (
                        display_map.squeeze(0).detach().float().cpu().numpy()
                    )
                    display_ground_truth = ground_truth_mask_for_image(
                        Path(image_path),
                        category,
                        tuple(int(value) for value in display_scores.shape),
                        ground_truth_index,
                    )
                    predicted_anomaly = (
                        display_scores >= VISUAL_ANOMALY_THRESHOLD
                    )
                    visual_localization_counts.append(
                        VisualLocalizationCounts(
                            category=category,
                            image_id=Path(image_path).stem,
                            source_mask_count=ground_truth_source_mask_count(
                                Path(image_path),
                                category,
                                ground_truth_index,
                            ),
                            true_positive=int(
                                np.logical_and(
                                    predicted_anomaly,
                                    display_ground_truth,
                                ).sum()
                            ),
                            false_positive=int(
                                np.logical_and(
                                    predicted_anomaly,
                                    ~display_ground_truth,
                                ).sum()
                            ),
                            false_negative=int(
                                np.logical_and(
                                    ~predicted_anomaly,
                                    display_ground_truth,
                                ).sum()
                            ),
                            true_negative=int(
                                np.logical_and(
                                    ~predicted_anomaly,
                                    ~display_ground_truth,
                                ).sum()
                            ),
                        )
                    )

    with scores_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    metrics_report_path: Path | None = None
    if args.calculate_metrics_report:
        metrics_report = calculate_metrics_report(rows)
        metrics_report["localization"] = {
            "primary": "yellow_to_red_visual_overlap",
            "yellow_to_red_visual_overlap": (
                calculate_visual_localization_report(visual_localization_counts)
            ),
            "display_ranking": calculate_localization_report(
                display_localization_samples,
                score_source=(
                    "z_score_display_map_downsampled_to_native_resolution"
                ),
            ),
            "raw_ranking_diagnostic": calculate_localization_report(
                raw_localization_samples,
                score_source="native_raw_anomaly_map_before_display_resize",
            ),
        }
        metrics_report["ground_truth_dir"] = str(ground_truth_dir)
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
                "localization_map_size": list(localization_map_size),
                "display_z_min": 0.0,
                "display_z_max": display_max,
                "overlay_alpha": args.overlay_alpha,
                "calculate_metrics_report": args.calculate_metrics_report,
                "ground_truth_dir": (
                    str(ground_truth_dir) if ground_truth_dir is not None else None
                ),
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
            "also calculate yellow-to-red visualization overlap, pixel "
            "AUROC, pixel average precision, and AUPRO@0.30 from exported "
            "ground-truth masks; save metrics_report.json."
        ),
    )
    parser.add_argument(
        "--ground-truth-dir",
        type=Path,
        help=(
            "Directory produced by export_juice_bottle_ground_truth_masks.py. "
            "Defaults to the ground_truth sibling of the input test directory."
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
