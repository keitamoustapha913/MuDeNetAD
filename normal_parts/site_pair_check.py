"""Discover reliable pairs and record path disagreements without product labels."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .bridge import discover
from .data import load_normals, read
from .five_product_audit import COUNTS
from .site_pair import fit, outline, predict, straight, view


def run(root):
    train = load_normals(root / "train/good")
    found = discover(train)
    if found is None:
        return None
    cut, axis = found
    bank = [v for im in train if (v := view(im, cut, axis)) is not None]
    if len(bank) < 0.9 * len(train):
        return None
    val = sorted(root.glob("validation/good/*.png"))
    paths = val + sorted(root.glob("test/*/*.png"))
    rows = []
    for p in paths:
        im = read(p)
        rows.append(view(im, cut, axis))
    valid = [i for i, v in enumerate(rows) if v is not None]
    batch = [rows[i] for i in valid]
    if sum(i < len(val) for i in valid) < 0.9 * len(val):
        return None
    scores = {}
    predictions = {}
    for seed in (42, 7):
        model = fit(bank, seed)
        s, curves = predict(model, batch)
        values = np.zeros((len(paths), s.shape[1]))
        values[valid] = s
        scores[str(seed)] = values.tolist()
        predictions[str(seed)] = dict(zip(valid, curves, strict=True))
    predictions["straight"] = {i: straight(rows[i]) for i in valid}
    images = {}
    for i, p in enumerate(paths[len(val) :], len(val)):
        key = p.parent.name + "/" + p.stem
        images[key] = {}
        if rows[i] is None:
            continue
        shape = im.shape[:2]
        t = (
            load_mask(root, p.parent.name, p, shape)
            if p.parent.name != "good"
            else np.zeros(shape, bool)
        )
        for seed, curves in predictions.items():
            for margin in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
                mask = outline(shape, axis, rows[i], curves[i], margin)
                images[key][seed + "_" + str(margin)] = [
                    int((mask & t).sum()),
                    int(mask.sum()),
                ]
    return {
        "n": len(val),
        "keys": list(images),
        "images": images,
        "scores": scores,
        "train": len(bank),
        "valid": sum(i < len(val) for i in valid),
    }


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = sorted(map(Path, sys.argv[1:]), key=lambda r: r.name)
    if [r.name for r in roots] != sorted(COUNTS):
        raise ValueError("Supply all five products")
    data = {}
    for root in roots:
        data[root.name] = run(root)
        print(root.name, data[root.name] and data[root.name]["train"], flush=True)
    with lzma.open("normal_parts_site_pair.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
