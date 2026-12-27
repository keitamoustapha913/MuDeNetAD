"""Measure local texture changes on the five collections."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .five_product_audit import COUNTS
from .site_novel import calibrate, fields, peak, small, train_models


def run(root):
    hist, nets = train_models(load_normals(root / "train/good"), (42, 7))
    limits = calibrate(hist, nets, load_normals(root / "validation/good"))
    print(root.name, limits, flush=True)
    rows = {}
    for p in sorted(root.glob("test/*/*.png")):
        im = read(p)
        key = p.parent.name + "/" + p.stem
        rows[key] = {}
        for s, f in fields(hist, small(im), nets).items():
            ratios = peak(f) / limits[s]
            if ratios.max() < 0.25:
                continue
            t = (
                load_mask(root, p.parent.name, p, im.shape[:2])
                if p.parent.name != "good"
                else None
            )
            resized = cv.resize(f, im.shape[1::-1])
            opts = []
            for cut in (0.2, 0.35, 0.5):
                m = resized > cut * f.max()
                opts.append([0 if t is None else int((t & m).sum()), int(m.sum())])
            rows[key][s] = [*(round(float(x), 6) for x in ratios), *opts]
    return [int(im.shape[0] * im.shape[1]), rows]


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    roots = [Path(v) for v in sys.argv[1:]]
    if sorted(r.name for r in roots) != sorted(COUNTS):
        raise ValueError("Supply all five collections")
    data = {r.name: run(r) for r in roots}
    with lzma.open("normal_parts_site_novel.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
