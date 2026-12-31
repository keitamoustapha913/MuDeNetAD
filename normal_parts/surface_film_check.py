"""Recount independently trained partial occlusion proposals from photographs."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import blemish
from .data import load_normals, read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS
from .surface_film import consensus, controls, fit_images, fit_one


def stress(model, valid, region):
    results = {}
    for name, options in [
        ("original", {}),
        ("no_softening", {"soften": False}),
        ("no_lightening", {"lighten": False}),
    ]:
        scores = []
        for image, truth in controls(valid[:20], region, seed=91, **options):
            result = model(image, verify_location=False)
            scores.append(
                2 * (result & truth).sum() / max(1, result.sum() + truth.sum())
            )
        results[name] = [sum(bool(x) for x in scores), float(np.mean(scores))]
    return results


def transfer(images, region, models):
    """Measure the cost of verification on paired simulated layers."""
    raw = [lambda im, m=m: m(im, verify_location=False) for m in models]
    rows = {"raw": [], "verified": []}
    for image, truth in controls(images, region, seed=91):
        for name, pair in (("raw", raw), ("verified", models)):
            result = consensus(pair, image, np.zeros_like(truth))
            rows[name].append(count(result, truth))
    return rows


def measure(root, *, raw=False):
    train = load_normals(root / "train/good")
    valid = load_normals(root / "validation/good")
    if raw:
        region = blemish.region(train)
        if region is None:
            return None
        models = [fit_one(train, valid, region, s) for s in (42, 7)]
        if None in models:
            return None
        paired = [stress(m, valid, region) for m in models]

        def predict(image, blank):
            return consensus(
                [lambda im, m=m: m(im, verify_location=False) for m in models],
                image,
                blank,
            )
    else:
        predict = fit_images(train, valid)
        if predict is None:
            return None
    records = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            blank = np.zeros(image.shape[:2], bool)
            result = predict(image, blank)
            if result.any():
                truth = (
                    blank
                    if group == "good"
                    else load_mask(root, group, path, blank.shape)
                )
                records[group + "/" + path.stem] = count(result, truth)
    if raw:
        images = (read(p) for p in sorted((root / "test/good").glob("*.png")))
        return {
            "stress": paired,
            "proposals": records,
            "transfer": transfer(images, region, models),
        }
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Disable location verification and run paired synthetic controls",
    )
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: measure(r, raw=args.raw) for r in args.roots},
            separators=(",", ":"),
        )
    )
