"""Compare excess item outlines and validation alarms against paired lengths."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_mobile_extra import Extra
from .shared_mobile_lengths import Pairs, segments
from .shared_mobile_remainder_report import compare, summarize
from .shared_mobile_templates import Search, Space, discover
from .shared_mobile_templates_report import gray
from .shared_texture_consistency_report import add


def fitted(search, images, n, m, seeds):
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
        extra = Extra.learn(pairs, space, images[:n], rows[:n], int(title))
        if extra is None:
            continue
        yield title, baseline, pairs, extra, rows


def study(search, images, n, m, seeds):
    for title, baseline, pairs, extra, rows in fitted(search, images, n, m, seeds):
        choices = [extra.options(im) for im in images[n:]]
        masks = []
        for old, opts, image, row in zip(
            baseline, choices[m:], images[n + m :], rows[n + m :], strict=True
        ):
            prior = old["learned"]
            if not old["prior"].any():
                prior = pairs.options(image, row).get("neural", prior)
            result = {"prior": prior}
            for key in ("all", "repeat", "checked"):
                result[key] = prior if old["prior"].any() else opts.get(key, prior)
            result["empty"] = prior if prior.any() else result["checked"]
            masks.append(result)
        yield (
            title,
            [extra.examples, f"{extra.minimum:.5f}"],
            [sum(k in o for o in choices[:m]) for k in ("repeat", "checked")],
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
            map(str, [root.name, title, "examples", *sizes, "validation", *alarms])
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
