"""Compare a single normal template to automatically discovered groups."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .variant_residual import VariantResidual


def run(root, seed, pooled):
    detector = VariantResidual.learn(
        load_normals(root / "train/good"),
        load_normals(root / "validation/good"),
        seed,
        pooled=pooled,
    )
    if detector is None:
        return None
    data = {
        "groups": len(detector.centers),
        "limit": float(detector.limit),
        "images": {},
    }
    for group in ("good", "logical_anomalies", "structural_anomalies"):
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            masks = detector.masks(im)
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            data["images"][group + "/" + path.stem] = [
                int(truth.sum()),
                {
                    k: [int((m & truth).sum()), int(m.sum())]
                    for k, m in masks.items()
                    if m.any()
                },
            ]
    return data


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed, root, out, mode = (
        int(sys.argv[1]),
        Path(sys.argv[2]),
        Path(sys.argv[3]),
        sys.argv[4],
    )
    data = run(root, seed, mode == "pooled")
    with lzma.open(out / f"{seed}-{root.name}-{mode}.json.xz", "wt") as stream:
        json.dump(data, stream, separators=(",", ":"), allow_nan=False)
