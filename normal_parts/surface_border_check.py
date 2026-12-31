"""Measure border refinement on synthetic controls and every shading proposal."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import blemish, live_shading
from .data import load_normals, read
from .logical_scan_check import count
from .surface_border import Border, examples, ratio, surround


def controls(model, valid, area, reflective):
    rows = {"exact": [], "expanded": []}
    for _, im, g, b in examples(valid, area, 1985, 248, reflective):
        for name, m in [("expanded", b), ("exact", g)]:
            if ratio(im, m) <= model.limit:
                continue
            bg = im[surround(im, m)].astype("f")
            hand = m & (
                np.linalg.norm(im.astype("f") - bg.mean(0), axis=-1)
                > 2 * (np.linalg.norm(bg.std(0)) + 1)
            )
            q = model.refine(im, m)
            rows[name].append(
                [200 * (z & g).sum() / (z.sum() + g.sum()) for z in (m, hand, q)]
            )
    return {
        k: {
            "n": len(v),
            "mean": np.mean(v, 0).tolist() if v else None,
            "worse": sum(int(c < a) for a, _, c in v),
        }
        for k, v in rows.items()
    }


def compare(root, valid, area, models, proposals):
    changes = {s: {} for s in models}
    for key, masks in proposals:
        group = key.split("/")[0]
        path = root / "test" / (key + ".png")
        im = read(path)
        for (seed, model), prior in zip(models.items(), masks, strict=True):
            new = model.refine(im, prior)
            if np.array_equal(prior, new):
                continue
            truth = (
                np.zeros_like(area, bool)
                if group == "good"
                else load_mask(root, group, path, area.shape)
            )
            changes[seed][key] = [count(m, truth) for m in (prior, new)]
    return {
        "changes": changes,
        "controls": {
            s: {
                "limit": m.limit,
                "boundary": m.boundary,
                "plain": controls(m, valid, area, False),
                "reflective": controls(m, valid, area, True),
            }
            for s, m in models.items()
        },
    }


def measure(root):
    train = load_normals(root / "train/good")
    area = blemish.region(train)
    if area is None:
        return None
    valid = load_normals(root / "validation/good")
    models = {s: m for s in (42, 7) if (m := Border.fit(train, area, s)) is not None}
    if not models:
        return None
    checks = [live_shading.fit_region(train, valid, area, s) for s in models]

    def proposals():
        for path in sorted(root.glob("test/*/*.png")):
            im = read(path)
            yield (
                path.parent.name + "/" + path.stem,
                [fn(im, np.zeros_like(area, bool)) for fn in checks],
            )

    return compare(root, valid, area, models, proposals())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps({r.name: measure(r) for r in args.roots}, allow_nan=False))
