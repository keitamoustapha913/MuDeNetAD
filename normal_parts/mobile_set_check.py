"""Check which normal sets support mobile component reasoning."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .five_product_audit import COUNTS
from .mobile_set import MobileSet
from .peak_set import discover, gradient, scan
from .site_set import sites


def run(root):
    paths = sorted(root.glob("train/good/*.png"))
    pop = discover([read(q) for q in paths[::12]])
    if pop.separation <= 1:
        return {}
    train = [read(q) for q in paths]
    val = [read(q) for q in sorted(root.glob("validation/good/*.png"))]

    def points(images):
        return np.stack(
            [scan(gradient(im), pop.radius, pop.count + 1) for im in images]
        )

    k = pop.count
    a, b = points(train), points(val)
    if (
        np.mean((b[..., 0] > pop.cutoff).sum(1) == k) < 0.95
        or sites(a[:, :k, 1:], b[:, :k, 1:], pop.radius)[1] >= 0.95
    ):
        return {}
    results = {}
    for seed in (42, 7):
        model = MobileSet.learn(train, val, pop, seed)
        if model is None:
            continue
        rows = {}
        for p in sorted(root.glob("test/*/*.png")):
            im = read(p)
            masks = model.inspect(im)
            truth = (
                load_mask(root, p.parent.name, p, im.shape[:2])
                if p.parent.name != "good"
                else np.zeros(im.shape[:2], bool)
            )
            rows[p.parent.name + "/" + p.stem] = [
                [int(truth.sum()), int((m & truth).sum()), int(m.sum())] for m in masks
            ]
        results[str(seed)] = rows
        print(root.name, seed, len(rows), flush=True)
    return results


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[1:]))
    if sorted(r.name for r in roots) != sorted(COUNTS):
        raise ValueError("Expected five products")
    data = {r.name: run(r) for r in roots}
    with lzma.open("normal_parts_mobile_set.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
