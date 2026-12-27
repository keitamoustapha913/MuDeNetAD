"""Recount displaced or absent detail after independent alignment."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .five_product_audit import COUNTS
from .link_check import collect
from .site_anchor import predict, ready, render, train_bank
from .site_hide import describe


def run(root):
    train, query, n, paths, shape = collect(root, ready)
    small = lambda x: np.stack([describe(im) for im in x])
    model = train_bank(train, small(train))
    print(root.name, model is not None, flush=True)
    if model is None:
        return None
    scores, positions = predict(model, query, small(query))
    images = {}
    for i, p in enumerate(paths, n):
        t = (
            load_mask(root, p.parent.name, p, shape)
            if p.parent.name != "good"
            else np.zeros(shape, bool)
        )
        record = {}
        for mode in ("raw", "expected", "union"):
            field = render(
                model, scores[i], positions[i], scores[:n, 1].min() * 0.75, mode
            )
            mask = cv.resize(field, shape[::-1]) > 0.5
            record[mode] = [int((t & mask).sum()), int(mask.sum())]
        images[p.parent.name + "/" + p.stem] = record
    return {"images": images, "scores": scores.tolist(), "keys": list(images), "n": n}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = sorted(map(Path, sys.argv[1:]), key=lambda r: r.name)
    if [r.name for r in roots] != sorted(COUNTS):
        raise ValueError("Supply all five products")
    data = {r.name: run(r) for r in roots}
    with lzma.open("normal_parts_site_anchor.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
