"""Measure unlearned center color differences on the patch conflict grids."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from localization_metrics import load_mask

from .data import read
from .detail_scale import outlines
from .logical_scan_check import count
from .patch_conflict import patches
from .role_vacancy_check import GROUPS


def difference(arr):
    neighbors = arr[..., 5:17].reshape(*arr.shape[:2], 4, 3)
    residual = np.abs(arr[..., 17:] - neighbors.mean(2)).mean(2)
    return cv.blur(residual, (3, 3))


def collect(root):
    limits = {d: 0.0 for d in (2, 6)}
    for path in sorted(root.glob("validation/good/*.png")):
        image = read(path)
        for d, previous in limits.items():
            limits[d] = max(previous, float(difference(patches(image, d)).max()))
    records = {str(d): {"limit": limit, "images": {}} for d, limit in limits.items()}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            for d, limit in limits.items():
                field = difference(patches(image, d))
                peak = float(field.max())
                if peak <= limit:
                    continue
                masks = list(outlines(field, image.shape[1::-1]))
                truth = (
                    np.zeros_like(masks[0])
                    if group == "good"
                    else load_mask(root, group, path, image.shape[:2])
                )
                records[str(d)]["images"][group + "/" + path.stem] = [
                    peak,
                    int(truth.sum()),
                    [count(m, truth)[1:] for m in masks],
                ]
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    for p in args.roots:
        print(json.dumps({p.name: collect(p)}, allow_nan=False), flush=True)
