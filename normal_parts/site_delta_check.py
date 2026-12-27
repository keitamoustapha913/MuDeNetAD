"""Refit normal contrast models and count candidate pixels."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv

from localization_metrics import load_mask

from .data import read
from .five_product_audit import COUNTS
from .site_delta import calibrate, context, evidence, fit, proposals


def run(root):
    def normals(split):
        return (read(p) for p in sorted((root / split / "good").glob("*.png")))

    bank = fit(normals("train"))
    limits = calibrate(bank, normals("validation"))
    ref = context(normals("validation"))
    rows = {}
    for p in sorted(root.glob("test/*/*.png")):
        im = read(p)
        key = p.parent.name + "/" + p.stem
        rows[key] = []
        truth = None
        for f in proposals(bank, limits, im):
            score = round(float(f.max()), 6)
            if score < 0.8:
                rows[key].append(None)
                continue
            if truth is None and p.parent.name != "good":
                truth = load_mask(root, p.parent.name, p, im.shape[:2])
            opts = []
            for cut in (0.1, 0.25, 0.5):
                m = f > cut * f.max()
                opts.append(
                    [0 if truth is None else int((m & truth).sum()), int(m.sum())]
                )
            rows[key].append([score, *opts, evidence(ref, im, f)])
    print(root.name, limits, flush=True)
    return rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    roots = list(map(Path, sys.argv[1:]))
    if sorted(r.name for r in roots) != sorted(COUNTS):
        raise ValueError("Supply all five collections")
    data = {r.name: run(r) for r in roots}
    with lzma.open("normal_parts_site_delta.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
