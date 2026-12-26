"""Ask the body detector for evidence even when all landmarks appear present."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .data import load_normals, read
from .separate_body import SeparateBody
from .tip_memory import TipMemory


def run(root, seed, cache=None):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    detector = learn_landmarks(train, seed, refine=True)

    def locate(im):
        return np.column_stack(detector.locate(im))

    rows = np.stack([locate(im) for im in train])
    held = np.stack([locate(im) for im in val])
    radius = float(getattr(detector, "radius", 3)) * max(train.shape[1:3]) / 96
    body = SeparateBody.learn(train, val, rows, held, radius, seed)
    model = TipMemory.learn(train, rows, body)
    limit = max(
        body.measure(im, row[:-1, :2])[0] for im, row in zip(val, held, strict=True)
    )
    result = {"limit": float(limit), "low": body.low, "high": body.high, "images": {}}
    tips = {}
    for group in ("good", "logical_anomalies", "structural_anomalies"):
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            row = locate(image)
            area, ends = body.measure(image, row[:-1, :2])
            if ends is None or area <= body.low:
                continue
            masks = model.masks(image, ends)
            tips[group + "/" + path.stem] = masks["hull"]
            truth = (
                load_mask(root, group, path, image.shape[:2])
                if group != "good"
                else np.zeros(image.shape[:2], bool)
            )
            result["images"][group + "/" + path.stem] = [
                float(area),
                float(row[-2, 2]),
                int(truth.sum()),
                {k: [int((m & truth).sum()), int(m.sum())] for k, m in masks.items()},
            ]
    if cache is not None:
        from .protected_results import records
        from .warning_cache import verified_masks

        result["minimum"] = float(held[:, -2, 2].min())
        result["overlaps"] = {}
        for s, record in records(Path(".")).items():
            result["overlaps"][s] = {
                key: int((old & tips[key]).sum())
                for key, _, old, _ in verified_masks(root, cache, s, record)
                if key in tips
            }
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    record = run(
        Path(sys.argv[2]), seed, Path(sys.argv[4]) if len(sys.argv) > 4 else None
    )
    with lzma.open(Path(sys.argv[3]) / f"{seed}.json.xz", "xt") as stream:
        json.dump(record, stream, allow_nan=False)
