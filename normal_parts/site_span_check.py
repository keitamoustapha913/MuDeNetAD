"""Fit normal spans before evaluating candidate outlines."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .five_product_audit import COUNTS
from .site_span import calibrate, evidence, learn


def run(root):
    train = load_normals(root / "train/good")
    models = {}
    results = {}
    for seed in ("42", "7"):
        model = learn(train, int(seed))
        if model is None:
            return None
        models[seed] = model
        results[seed] = {
            "limits": calibrate(model, load_normals(root / "validation/good")),
            "photos": {},
        }
    for path in sorted(root.glob("test/*/*.png")):
        im = read(path)
        key = path.parent.name + "/" + path.stem
        for seed, model in models.items():
            limits = results[seed]["limits"]
            e = evidence(model, im, limits[3]) if limits else None
            row = None
            if e:
                values, mask, path_mask = e
                hit = path_hit = 0
                if path.parent.name != "good":
                    truth = load_mask(root, path.parent.name, path, mask.shape)
                    hit = int((truth & mask).sum())
                    path_hit = int((truth & path_mask).sum())
                row = [
                    values,
                    hit,
                    int(mask.sum()),
                    mask.size,
                    path_hit,
                    int(path_mask.sum()),
                ]
            results[seed]["photos"][key] = row
    return results


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    roots = list(map(Path, sys.argv[1:]))
    if sorted(r.name for r in roots) != sorted(COUNTS):
        raise ValueError("Supply all five collections")
    data = {}
    for r in roots:
        data[r.name] = run(r)
        print(r.name, bool(data[r.name]), flush=True)
    with lzma.open("normal_parts_site_span.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
