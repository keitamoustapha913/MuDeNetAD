"""Diagnostic only. Measure information lost by giving each region/type one decision."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask
from masked_inventory import BLOCKS, SIDE, TYPES, encode, patches, unpack, vocabulary
from masked_partition import learned
from normal_parts.data import read


def optimum(labels, truth):
    # For optimal Dice d, including a cell improves the score iff its
    # positive fraction exceeds d/2. Scan all prefixes in descending order.
    size = np.bincount(labels.ravel())
    hits = np.bincount(labels[truth], minlength=len(size))
    if not hits.sum():
        raise ValueError("Need a positive mask")
    order = np.argsort(-hits / np.maximum(size, 1))
    return float((2 * hits[order].cumsum() / (hits.sum() + size[order].cumsum())).max())


def diagnose(root):
    bank = torch.stack(
        [patches(read(p)) for p in sorted((root / "train/good").glob("*.png"))]
    )
    models = []
    for seed in (42, 7):
        order = learned(bank, seed)
        models.append((vocabulary(bank, seed), order.argsort() // SIDE**2))
    results = []
    for path in sorted((root / "test/logical_anomalies").glob("*.png")):
        image = read(path)
        truth = load_mask(root, path.parent.name, path, image.shape[:2]).astype(bool)

        def bound(ids, image=image, truth=truth):
            grid = unpack(ids)[0].numpy().astype("f")
            labels = cv.resize(
                grid, image.shape[1::-1], interpolation=cv.INTER_NEAREST
            ).astype(int)
            return optimum(labels, truth)

        ids = torch.arange(BLOCKS * SIDE**2)
        row = [bound(ids)]
        for centers, region in models:
            appearance = encode(patches(image), centers).flatten()
            row.extend(
                [bound(appearance + TYPES * g) for g in (ids // SIDE**2, region)]
            )
        results.append(row)
    return [root.name, len(results), np.mean(results, axis=0).tolist()]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(diagnose(Path(sys.argv[1]))))
