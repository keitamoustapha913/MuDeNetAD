"""Refit normal silhouettes and evaluate missing foreground."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .outline_completion import border, gray
from .stable_outline import StableOutline, interior_gaps, local_gaps, stability


def probe(model, images):
    """Compare equal edits on identical photographs at multiple hole sizes."""
    rng = np.random.default_rng(2026)
    results = {}
    for im in images:
        g = gray(im)
        radius = max(1, min(g.shape) // 20)
        inside = (
            cv.distanceTransform(np.uint8(g > model.outline.threshold), cv.DIST_L2, 5)
            > radius
        )
        points = np.argwhere(inside)
        if not len(points):
            continue
        y, x = points[rng.integers(len(points))]
        for r in (max(1, radius // 4), radius // 2, radius):
            mask = cv.circle(np.zeros_like(g), (int(x), int(y)), r, 1, -1) > 0
            edited = im.copy()
            edited[mask] = np.median(border(g))
            labels, scores = model.outline.fields(edited)["learned"]
            local = local_gaps(labels, scores, model.local)
            for name, pred in (
                ("global", scores[labels] > model.global_limit),
                ("local", local),
                (
                    "interior",
                    local if local.any() else interior_gaps(labels, scores, model.core),
                ),
            ):
                hits = int((pred & mask).sum())
                count = results.setdefault((name, r), [0, 0, 0, 0, 0])
                for i, value in enumerate(
                    (1, int(hits > 0), hits, int(mask.sum()), int(pred.sum()))
                ):
                    count[i] += value
    return {f"{k}_{r}": v for (k, r), v in results.items()}


def evaluate(model, root):
    images = {}
    for path in sorted(root.glob("test/*/*.png")):
        im = read(path)
        opts = model.options(im)
        g = path.parent.name
        t = load_mask(root, g, path, im.shape[:2]) if g != "good" else im[:, :, 0] < 0
        images[g + "/" + path.stem] = [
            int(t.sum()),
            {k: [int((v & t).sum()), int(v.sum())] for k, v in opts.items()},
        ]
    return {
        "threshold": model.outline.threshold,
        "limits": {"_".join(k): v for k, v in model.outline.limits.items()},
        "images": images,
    }


def run(root, folder, seed):
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    model = StableOutline.learn(train, val, seed)
    if model is not None:
        print(seed, probe(model, val), flush=True)
    data = {
        "stability": stability(train),
        "report": evaluate(model, root) if model else None,
    }
    with lzma.open(folder / f"{root.name}{seed}.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
