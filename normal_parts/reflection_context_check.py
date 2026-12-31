"""Compare normal brightness predictions with and without uncertainty scaling."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import change_regions, reflection_context, surface_choice, surface_glint
from .data import load_normals, read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS


def inserts(
    train, valid, mask, images, neural, *, axes=(2, 7), brightness=40, placement=42
):
    crop, inside, bounds = surface_glint.prepare(train, valid, mask)
    edge = surface_glint.fit(train, valid, mask)
    rng = np.random.default_rng(placement)
    results = []
    for im in images:
        g, s = cv.split(surface_glint.channels(im[crop]))
        m = (g >= bounds[0]) & (s <= bounds[1]) & inside
        dist = cv.distanceTransform(m.astype("B"), cv.DIST_L2, 5)
        for band in ((2, 4), (10, 20)):
            coords = np.argwhere((dist >= band[0]) & (dist < band[1]))
            if not len(coords):
                continue
            y, x = coords[rng.integers(len(coords))]
            spot = np.zeros_like(g)
            cv.ellipse(
                spot,
                (int(x), int(y)),
                axes,
                int(rng.integers(180)),
                0,
                360,
                brightness,
                -1,
            )
            spot = cv.GaussianBlur(spot, (5, 5), 0.8)
            edited = im.copy()
            edited[crop] = cv.add(edited[crop], cv.cvtColor(spot, cv.COLOR_GRAY2BGR))
            results.append(
                [band[0]]
                + [
                    int(fn(edited, np.zeros_like(mask))[crop][y, x])
                    for fn in (edge, neural)
                ]
            )
    return {
        str(b): {
            "cases": len(rows),
            "edge": sum(r[1] for r in rows),
            "neural": sum(r[2] for r in rows),
        }
        for b in (2, 10)
        if (rows := [r for r in results if r[0] == b])
    }


def measure(root, seed, *, synthetic=False, wide=False, contrast=False, variants=False):
    train = load_normals(root / "train/good")
    regions = change_regions.stable(train)
    i, _, _ = surface_choice.choose(train, regions, 42)
    if i is None:
        return None
    valid = load_normals(root / "validation/good")
    prepared = surface_glint.prepare(train, valid, regions[i])
    if prepared is None:
        return None
    crop, inside, bounds = prepared
    score = reflection_context.learn(
        train, crop, inside, bounds, seed, wide=wide, contrast=contrast
    )
    if score is None:
        return None
    thresholds = np.max(
        [
            [z.max() for z, _ in score(im, control=True)]
            for batch in (train, valid)
            for im in batch
        ],
        0,
    )
    if synthetic or variants:

        def predict(image, blank):
            z, m = score(image)
            output = blank.copy()
            if thresholds[0] > 0:
                output[crop] = surface_glint.supported(z, m, thresholds[0])
            return output

        images = (read(path) for path in sorted((root / "test/good").glob("*.png")))
        if variants:
            photos = list(images)
            return {
                f"{a}x{b}-{value}": inserts(
                    train,
                    valid,
                    regions[i],
                    photos,
                    predict,
                    axes=(a, b),
                    brightness=value,
                    placement=17,
                )
                for a, b, value in ((1, 10, 55), (3, 4, 30), (2, 7, 24))
            }
        return inserts(train, valid, regions[i], images, predict)
    result = {"proposals": {}, "unscaled": {}}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            blank = np.zeros(image.shape[:2], bool)
            for records, limit, (z, m) in zip(
                result.values(), thresholds, score(image, control=True), strict=True
            ):
                if limit <= 0 or z.max() <= limit:
                    continue
                proposal = blank.copy()
                proposal[crop] = surface_glint.supported(z, m, limit)
                if proposal.any():
                    gt = (
                        blank
                        if group == "good"
                        else load_mask(root, group, path, blank.shape)
                    )
                    records[group + "/" + path.stem] = count(proposal, gt)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--variants", action="store_true")
    method = parser.add_mutually_exclusive_group()
    method.add_argument("--wide", action="store_true")
    method.add_argument("--contrast", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {
                r.name: measure(
                    r,
                    args.seed,
                    synthetic=args.synthetic,
                    wide=args.wide,
                    contrast=args.contrast,
                    variants=args.variants,
                )
                for r in args.roots
            },
            separators=(",", ":"),
        )
    )
