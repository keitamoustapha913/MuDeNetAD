"""Measure color agreement before scoring the proposed outline."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv

from localization_metrics import load_mask

from .data import load_normals, read
from .site_stain import learn, predict


def run(root):
    fit = learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good")
    )
    if fit is None:
        return None
    rows = {}
    for p in sorted(root.glob("test/*/*.png")):
        im = read(p)
        mask, core, common = predict(fit, im)
        hit = 0
        if p.parent.name != "good":
            t = load_mask(root, p.parent.name, p, im.shape[:2])
            hit = int((t & mask).sum())
        rows[p.parent.name + "/" + p.stem] = [hit, int(mask.sum()), core, common]
    return fit[0], rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    data = {}
    for root in map(Path, sys.argv[1:]):
        data[root.name] = run(root)
        print(root.name, data[root.name] is not None, flush=True)
    with lzma.open("normal_parts_site_stain.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
