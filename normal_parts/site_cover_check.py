"""Measure the same missing-texture check on each normal collection."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .site_cover import Cover


def evaluate(model, root):
    rows = {}
    for path in sorted(root.glob("test/*/*.png")):
        image = read(path)
        proposals = model.proposals(image)
        g = path.parent.name
        truth = (
            load_mask(root, g, path, image.shape[:2])
            if g != "good"
            else image[:, :, 0] < 0
        )
        opts = {
            q: [z, int((m & truth).sum()), int(m.sum())]
            for q, (z, m) in proposals.items()
        }
        rows[g + "/" + path.stem] = [int(truth.sum()), opts]
    return [model.limits, rows]


def fit(root):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    return {str(s): evaluate(Cover.learn(train, val, s), root) for s in (42, 7)}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    with lzma.open("normal_parts_site_cover.xz") as f:
        data = json.load(f)
    for root in map(Path, sys.argv[1:]):
        if fit(root) != data[root.name]:
            raise ValueError(f"Different predictions for {root.name}")
        print(root.name, "verified", flush=True)
