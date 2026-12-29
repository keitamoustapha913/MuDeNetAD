"""Measure fine detail alarms before any product model selection."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .site_fine_change import FineChange


def evaluate(root, model):
    for group in ("good", "structural_anomalies", "logical_anomalies"):
        paths = sorted((root / "test" / group).glob("*.png"))
        if not paths:
            raise ValueError(f"No test photos in {root}/test/{group}")
        alarms = hits = 0
        total = 0.0
        for path in paths:
            image = read(path)
            blank = np.zeros(image.shape[:2], bool)
            mask = model.predict(image, blank)
            if mask.shape != blank.shape or mask.dtype != bool:
                raise ValueError(f"Expected a boolean pixel mask for {path}")
            if group != "good":
                truth = load_mask(root, group, path, blank.shape)
                if not truth.any():
                    raise ValueError(f"Empty annotation for {path}")
            if not mask.any():
                continue
            alarms += 1
            if group != "good":
                overlap = int((mask & truth).sum())
                hits += int(overlap > 0)
                total += 200 * overlap / (mask.sum() + truth.sum())
        if group == "good":
            yield group, len(paths), alarms, None, None
        else:
            yield group, len(paths), alarms, hits, round(total / len(paths), 3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--sampling", choices=("shared", "held", "hard", "mixed"), default="shared"
    )
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print("product seed sampling group photos alarms overlaps mean_dice_percent")
    for root in args.roots:
        model = FineChange.learn(
            load_normals(root / "train/good"),
            load_normals(root / "validation/good"),
            args.seed,
            sampling=args.sampling,
        )
        for row in evaluate(root, model):
            print(root.name, args.seed, args.sampling, *row, flush=True)
