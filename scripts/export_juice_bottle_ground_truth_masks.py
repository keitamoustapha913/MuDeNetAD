"""Export merged juice-bottle ground-truth masks and review overlays.

This utility is for post-inference localization evaluation only.  It must not
be used in fitting, calibration, threshold selection, or inference.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


CLASSES = ("logical_anomalies", "structural_anomalies")
OLD_FILENAMES = (
    "approximate_anomaly_mask.png",
    "approximate_anomaly_overlay.png",
    "anomaly_ground_truth_mask.png",
    "anomaly_ground_truth_overlay.png",
)


def merge_masks(mask_paths: list[Path]) -> np.ndarray:
    """Merge all ground-truth masks for one image by pixelwise maximum."""

    if not mask_paths:
        raise FileNotFoundError("Anomaly image has no ground-truth mask files")
    merged: np.ndarray | None = None
    for path in mask_paths:
        mask = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
        if merged is None:
            merged = mask
        elif mask.shape != merged.shape:
            raise ValueError(f"Mismatched mask shape in {path}: {mask.shape} != {merged.shape}")
        else:
            merged = np.maximum(merged, mask)
    assert merged is not None
    return merged


def render_overlay(image_path: Path, merged_mask: np.ndarray) -> Image.Image:
    image = Image.open(image_path).convert("RGBA")
    if image.size != (merged_mask.shape[1], merged_mask.shape[0]):
        raise ValueError(f"Image/mask size mismatch for {image_path}")
    mask = Image.fromarray(merged_mask, mode="L")
    tint = Image.new("RGBA", image.size, (255, 0, 0, 0))
    tint.putalpha(mask.point(lambda value: round(value * 0.45)))
    image.alpha_composite(tint)
    edge = mask.filter(ImageFilter.FIND_EDGES).point(lambda value: 255 if value else 0)
    outline = Image.new("RGBA", image.size, (255, 235, 0, 0))
    outline.putalpha(edge)
    image.alpha_composite(outline)
    return image.convert("RGB")


def export(source_test: Path, ground_truth: Path, output: Path) -> list[dict[str, object]]:
    manifest: list[dict[str, object]] = []
    for class_name in CLASSES:
        truth_class = ground_truth / class_name
        for truth_dir in sorted(path for path in truth_class.iterdir() if path.is_dir()):
            image_id = truth_dir.name
            image_path = source_test / class_name / f"{image_id}.png"
            if not image_path.is_file():
                raise FileNotFoundError(f"No matching test image for {truth_dir}")
            mask_paths = sorted(truth_dir.glob("*.png"))
            merged = merge_masks(mask_paths)
            output_dir = output / class_name / image_id
            output_dir.mkdir(parents=True, exist_ok=True)
            for filename in OLD_FILENAMES:
                (output_dir / filename).unlink(missing_ok=True)
            mask_path = output_dir / f"{image_id}.png"
            overlay_path = output_dir / f"{image_id}_overlay.png"
            Image.fromarray(merged, mode="L").save(mask_path)
            render_overlay(image_path, merged).save(overlay_path)
            manifest.append(
                {
                    "test_image": str(image_path.resolve()),
                    "class": class_name,
                    "image_id": image_id,
                    "ground_truth_source_masks": [str(path.resolve()) for path in mask_paths],
                    "merge_operation": "pixelwise maximum",
                    "merged_mask": str(mask_path.relative_to(output)),
                    "overlay": str(overlay_path.relative_to(output)),
                    "use": "post-inference localization evaluation only",
                }
            )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    rows = export(args.test.resolve(), args.ground_truth.resolve(), args.output.resolve())
    (args.output / "annotation_manifest.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    (args.output / "README.md").write_text(
        "# Juice-bottle ground-truth anomaly masks\n\n"
        "This directory contains exact ground-truth masks copied from "
        f"`{args.ground_truth.resolve()}`. "
        "When a ground-truth image directory contains more than one PNG, "
        "the exported mask is their pixelwise maximum. Overlays apply that "
        "merged mask to the matching test image.\n\n"
        "These assets are strictly post-inference localization-evaluation "
        "data. They must never be used for model fitting, calibration, "
        "threshold selection, or inference.\n",
        encoding="utf-8",
    )
