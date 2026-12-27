"""Recount synthetic color loss on repeated supports."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .five_product_audit import COUNTS
from .site_support import discover, fit, proposal, thickness


def run(root):
    train = load_normals(root / "train/good")
    found = discover(train)
    if found is None:
        return None
    val = load_normals(root / "validation/good")
    result = {}
    for seed in (42, 7):
        model = fit(train, found, seed)
        if model is None:
            return None
        scores = [p[0] for im in val if (p := proposal(im, found, model)) is not None]
        if len(scores) < 0.8 * len(val):
            return None
        limit = max(scores)
        print(root.name, seed, model[1:], limit, flush=True)
        rows = {}
        for p in sorted(root.glob("test/*/*.png")):
            k = p.parent.name + "/" + p.stem
            im = read(p)
            rows[k] = None
            rec = proposal(im, found, model)
            if rec is None:
                continue
            score, f, coverage, masks = rec
            truth = (
                load_mask(root, p.parent.name, p, im.shape[:2])
                if p.parent.name != "good"
                else None
            )
            opts = [
                [0 if truth is None else int((m & truth).sum()), int(m.sum())]
                for m in masks
            ]
            rows[k] = [score, f, coverage, *opts, thickness(im, found)]
        result[str(seed)] = [limit, rows, max(thickness(im, found) for im in val)]
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[1:]))
    if sorted(r.name for r in roots) != sorted(COUNTS):
        raise ValueError("Supply all five products")
    data = {r.name: run(r) for r in roots}
    with lzma.open("normal_parts_site_support.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
