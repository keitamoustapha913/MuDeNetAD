"""Evaluate local alignment only on warnings originating from length checks."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_mobile_alignment import Alignment, variants
from .shared_mobile_extra_report import fitted
from .shared_mobile_rays import Rays
from .shared_mobile_remainder_report import summarize
from .shared_mobile_templates import Search, discover
from .shared_mobile_templates_report import gray
from .shared_texture_consistency_report import add


def study(search, images, n, m, seeds):
    for title, baseline, pairs, extra, rows in fitted(search, images, n, m, seeds):
        model = Rays.learn(pairs, extra.space, images[:n], rows[:n], int(title))
        if model is None:
            continue
        align = Alignment.learn(pairs, images[:n], rows[:n])
        masks = []
        selected = 0
        for old, image, row in zip(
            baseline, images[n + m :], rows[n + m :], strict=True
        ):
            prior = old["learned"]
            eligible = False
            if not old["prior"].any():
                pair = pairs.options(image, row).get("neural")
                third = extra.options(image).get("checked")
                if third is not None:
                    prior = third
                elif pair is not None:
                    prior = pair
                    eligible = True
                elif not prior.any():
                    ray = model.options(image, extra).get("confident")
                    if ray is not None:
                        prior = ray
                        eligible = True
            if eligible:
                pts, score = extra.candidates(image)
                if len(pts) >= 2:
                    points = pts[np.argsort(-score)[:2]]
                    angles, _ = model.predict(image, points)
                    masks.append(variants(prior, *align.predict(image, points, angles)))
                    selected += 1
                    continue
            masks.append(
                dict.fromkeys(("prior", "wider", "fixed", "replace", "union"), prior)
            )
        yield title, align.widths, selected, masks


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
    for title, sizes, selected, masks in study(
        Search(*proposal), images, len(paths), len(valid), (42, 7)
    ):
        used = True
        yield " ".join(
            map(str, [root.name, title, "lengths", *sizes, "selected", selected])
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
