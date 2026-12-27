"""Refit normal gap and roughness models and check orientation controls."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .site_seam import candidates, scan
from .stable_outline import StableOutline


def counts(fields, truth):
    return {
        name: [int((m & truth).sum()), int(m.sum())] for name, m in candidates(*fields)
    }


def evaluate(model, root):
    out = {}
    for path in sorted(root.glob("test/*/*.png")):
        image = read(path)
        record = scan(model, image)
        if record is None:
            continue
        _, _, fields = record
        g = path.parent.name
        truth = (
            load_mask(root, g, path, image.shape[:2])
            if g != "good"
            else image[:, :, 0] < 0
        )
        out[g + "/" + path.stem] = counts(fields, truth)
    return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    with lzma.open("normal_parts_site_seam.xz") as f:
        records = json.load(f)[root.name]
    for s, record in records.items():
        model = StableOutline.learn(train, val, int(s))
        if evaluate(model, root) != record:
            raise ValueError("Different seam counts")
        print(s, len(record), "verified", flush=True)
