"""Compare neural and length-only pair checks against the same mobile inventory."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_mobile_lengths import Pairs, segments
from .shared_mobile_remainder_report import compare, summarize
from .shared_mobile_templates import Search, Space, discover
from .shared_mobile_templates_report import gray
from .shared_texture_consistency_report import add


def study(search, images, n, m, seeds):
    p, _ = search.observe(images)
    space = Space.learn(search, images[:n], p[:n])
    rows = [
        segments(im, pts[: search.count], space)
        for im, pts in zip(images, p, strict=True)
    ]
    for title, baseline in compare(search, images, n, m, seeds):
        if baseline is None:
            continue
        pairs = Pairs.learn(images[:n], rows[:n], space.radius, int(title))
        if pairs is None:
            continue
        choices = [
            pairs.options(im, row) for im, row in zip(images[n:], rows[n:], strict=True)
        ]
        limit = max(
            (o["strength"] for o in choices[:m] if "length" in o), default=-np.inf
        )
        masks = []
        for old, opts in zip(baseline, choices[m:], strict=True):
            result = {"prior": old["learned"]}
            for key in ("length", "neural"):
                result[key] = (
                    old["learned"]
                    if old["prior"].any()
                    else opts.get(key, old["learned"])
                )
            result["calibrated"] = (
                result["length"]
                if opts.get("strength", -np.inf) > limit
                else result["prior"]
            )
            result["fill"] = (
                old["learned"] if old["learned"].any() else result["neural"]
            )
            masks.append(result)
        yield (
            title,
            [*pairs.sizes, "limit", limit],
            [sum(k in o for o in choices[:m]) for k in ("length", "neural")],
            masks,
        )


def run(root):
    paths = sorted(root.glob("train/good/*.png"))
    images = [gray(p) for p in paths[:40]]
    proposal = discover(images)
    if proposal is None:
        yield f"{root.name} inactive"
        return
    valid = sorted(root.glob("validation/good/*.png"))
    test = sorted(root.glob("test/*/*.png"))
    images.extend(gray(p) for p in paths[40:] + valid + test)
    used = False
    for title, sizes, alarms, masks in study(
        Search(*proposal), images, len(paths), len(valid), (42, 7)
    ):
        used = True
        yield " ".join(
            map(str, [root.name, title, "lengths", *sizes, "validation", *alarms])
        )
        rows = {}
        for path, options in zip(test, masks, strict=True):
            shape = read(path).shape[:2]
            label = path.parent.name
            truth = (
                np.zeros(shape, bool)
                if label == "good"
                else load_mask(root, label, path, shape)
            )
            add(
                rows,
                label,
                truth,
                {
                    key: cv.resize(
                        v.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST
                    )
                    > 0
                    for key, v in options.items()
                },
            )
        for row in summarize(rows):
            yield f"{root.name} {title} {row}"
    if not used:
        yield f"{root.name} no pair"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        for line in run(root):
            print(line, flush=True)
