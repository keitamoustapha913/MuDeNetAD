"""Discover stable counts and evaluate site occupancy on qualifying populations."""

import json
import lzma
import sys
from dataclasses import asdict
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .five_product_audit import COUNTS
from .peak_set import discover, gradient, scan
from .site_set import Occupancy, sites


def run(root, contrast=False):
    train = sorted(root.glob("train/good/*.png"))
    val = sorted(root.glob("validation/good/*.png"))
    pop = discover([read(q) for q in train[::12]])
    info = asdict(pop)
    print(root.name, info, flush=True)
    if pop.separation <= 1:
        return info, {}

    def points(paths):
        return np.stack(
            [scan(gradient(read(p)), pop.radius, pop.count + 1) for p in paths]
        )

    a, b = points(train), points(val)
    k = pop.count
    info["validation"] = float(np.mean((b[..., 0] > pop.cutoff).sum(1) == k))
    centers, rate, complete = sites(a[:, :k, 1:], b[:, :k, 1:], pop.radius)
    info["stable"] = rate
    info["complete"] = complete
    print(root.name, "sites", centers.round(1), rate, flush=True)
    if rate < 0.95 or info["validation"] < 0.95:
        return info, {}
    images = np.stack([read(p) for p in train])
    models = {str(s): Occupancy.learn(images, centers, s, contrast) for s in (42, 7)}
    for seed, model in models.items():
        valid = np.stack([model.predict(read(p))[1] for p in val])
        info[seed] = [model.typical.tolist(), valid.tolist()]
        print(
            seed, model.typical, np.percentile(valid, [0, 1, 50, 99, 100]), flush=True
        )
    results = {}
    for path in sorted(root.glob("test/*/*.png")):
        im = read(path)
        key = path.parent.name + "/" + path.stem
        truth = (
            load_mask(root, path.parent.name, path, im.shape[:2])
            if path.parent.name != "good"
            else np.zeros(im.shape[:2], bool)
        )
        rows = {}
        for seed, model in models.items():
            counts, ratios, mask = model.predict(im)
            rows[seed] = [
                counts.tolist(),
                ratios.tolist(),
                [int(truth.sum()), int((mask & truth).sum()), int(mask.sum())],
            ]
        results[key] = rows
    return info, results


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    contrast = sys.argv[1:2] == ["--contrast"]
    roots = list(map(Path, sys.argv[2:] if contrast else sys.argv[1:]))
    name = "site_contrast" if contrast else "site_set"
    if sorted(r.name for r in roots) != sorted(COUNTS):
        raise ValueError("Expected five products")
    data = {r.name: run(r, contrast) for r in roots}
    with lzma.open(f"normal_parts_{name}.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
