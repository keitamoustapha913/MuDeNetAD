"""Check both count and separator forecasts on the same automatically located sites."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .extent_mass_results import read as archive
from .site_frame import Trellis, profiles
from .site_mass import learn
from .site_route import discover_route


def check(root, previous):
    images = np.stack([read(p) for p in sorted(root.glob("train/good/*.png"))])
    valid = [read(p) for p in sorted(root.glob("validation/good/*.png"))]
    mode, _, centers = discover_route(images, valid)
    if mode != "stationary":
        raise ValueError("Route changed")
    geom, x, v = profiles(images, valid, centers)
    models = {
        s: (
            learn(images, centers, s, True, True),
            Trellis.from_profiles(geom, x, v, s),
            Trellis.from_profiles(geom, x, v, s, True),
        )
        for s in (42, 7)
    }
    print(
        "Strips",
        len(geom.strips),
        [np.isfinite(t.limits).sum() for t in models[42][1:]],
        flush=True,
    )
    records = {}
    for p in sorted(root.glob("test/*/*.png")):
        im = read(p)
        key = p.parent.name + "/" + p.stem
        truth = (
            load_mask(root, p.parent.name, p, im.shape[:2])
            if p.parent.name != "good"
            else np.zeros(im.shape[:2], bool)
        )
        rows = {}
        for s, (model, net, contrast) in models.items():
            first = model.predict(im)[-1]
            masks = [first, net.predict(im, first), contrast.predict(im, first)]
            rows[str(s)] = [
                [int(truth.sum()), int((m & truth).sum()), int(m.sum())] for m in masks
            ]
            if rows[str(s)][0] != previous[key]["mass" + str(s)]:
                raise ValueError("Changed base predictions")
        records[key] = rows
    return records


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    data = archive("site_chroma")
    roots = list(map(Path, sys.argv[1:]))
    if sorted(r.name for r in roots) != sorted(archive("site_set")):
        raise ValueError("Supply all five products")
    out = {r.name: check(r, data[r.name][1]) for r in roots if r.name in data}
    with lzma.open("normal_parts_site_frame.xz", "wt") as f:
        json.dump(out, f, allow_nan=False)
