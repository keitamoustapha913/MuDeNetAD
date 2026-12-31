"""Measure darkening proposals, healthy alarms and artificial darkening controls."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import change_regions, exposed_material, material_shade, surface_choice
from .data import load_normals, read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS


def controls(images, models, prepared, *, partial=None):
    rng = np.random.default_rng(91 if partial is None else 126)
    crop, inside, bounds = prepared
    scores = []
    for im in images:
        a = im[crop]
        target = exposed_material.support(a, inside, bounds)
        if partial is not None:
            theta = rng.uniform(-np.pi, np.pi)
            if not target.any():
                continue
            if partial:
                y, x = np.indices(inside.shape)
                position = np.cos(theta) * x + np.sin(theta) * y
                target &= position <= np.median(position[target])
        alpha = cv.GaussianBlur(target.astype("f"), (9, 9), rng.uniform(0.5, 2))[
            ..., None
        ]
        factor = rng.uniform(0.08, 0.65) * rng.uniform(0.55, 1.45, 3)
        edited = im.copy()
        edited[crop] = np.uint8(a + alpha * (a * factor - a))
        masks = [fn(edited) for fn in models]
        masks.append(np.logical_or.reduce(masks))
        scores.append(
            [2 * (target & m).sum() / max(1, target.sum() + m.sum()) for m in masks]
        )
    return np.mean(scores, axis=0).tolist() if scores else None


def measure(root, seed, *, heldout=False):
    train = load_normals(root / "train/good")
    areas = change_regions.stable(train)
    i, _, _ = surface_choice.choose(train, areas, 42)
    if i is None:
        return None
    valid = load_normals(root / "validation/good")
    shade = material_shade.fit(train, valid, areas=areas)
    check = exposed_material.fit(train, valid, areas[i], shade, seed, audit=True)
    if check is None:
        return None
    propose, models, limits, prepared = check
    if heldout:
        images = load_normals(root / "test/good")
        return {
            key: controls(images, models, prepared, partial=partial)
            for key, partial in (("full", False), ("partial", True))
        }
    result = {
        "limits": list(map(int, limits)),
        "synthetic": controls(valid, models, prepared),
        "proposals": {},
        "healthy_alarms": [0, 0],
    }
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            blank = np.zeros(im.shape[:2], bool)
            region = shade(im, blank)
            if group == "good":
                for j, fn in enumerate(models):
                    result["healthy_alarms"][j] += int(fn(im).sum() > limits[j])
            mask = propose(im, region)
            if mask.any():
                gt = (
                    blank
                    if group == "good"
                    else load_mask(root, group, path, blank.shape)
                )
                result["proposals"][group + "/" + path.stem] = [
                    int(region.sum()),
                    count(mask, gt),
                ]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--heldout", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: measure(r, args.seed, heldout=args.heldout) for r in args.roots},
            separators=(",", ":"),
        )
    )
