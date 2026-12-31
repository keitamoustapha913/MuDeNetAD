"""Audit changes to edge outlines and evaluate independent synthetic overlaps."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import change_regions, surface_coherence
from .data import load_normals, read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS
from .surface_palette import Palette


def controls(model, valid):
    rng = np.random.default_rng(1284)
    centers = np.argwhere(
        cv.erode(
            model.area.astype("B"),
            np.ones((51, 51), "B"),
            borderType=cv.BORDER_CONSTANT,
            borderValue=0,
        )
    )
    if not len(centers):
        return None
    samples = {"exact": [], "expanded": []}
    for im in valid:
        y, x = centers[rng.integers(len(centers))]
        truth = np.zeros(model.area.shape, "B")
        cv.ellipse(
            truth, (int(x), int(y)), (16, 10), float(rng.uniform(0, 180)), 0, 360, 1, -1
        )
        alpha = cv.GaussianBlur(truth.astype("f"), (5, 5), 0.9)[..., None]
        # Reflective gray inserts vary in brightness across their width.
        profile = rng.uniform(55, 180) + 60 * np.sin(np.arange(im.shape[1]) / 4)
        edited = (
            np.rint((1 - alpha) * im + alpha * profile[None, :, None])
            .clip(0, 255)
            .astype("B")
        )
        expanded = cv.dilate(truth, np.ones((13, 13), "B")) > 0
        for name, prior in (("expanded", expanded), ("exact", truth > 0)):
            out = model.candidate(edited, prior)
            refined = model.refine(edited, prior)
            samples[name].append(
                [
                    float(200 * (truth & m).sum() / (truth.sum() + m.sum()))
                    for m in (prior, out, refined)
                ]
            )
    return {name: summary(values) for name, values in samples.items()}


def summary(values):
    a = np.asarray(values)
    return {
        "n": len(values),
        "mean": a.mean(0).tolist(),
        "improved": int((a[:, 2] > a[:, 0]).sum()),
        "worse": int((a[:, 2] < a[:, 0]).sum()),
    }


def measure(root):
    train, valid = [load_normals(root / g / "good") for g in ("train", "validation")]
    mask = change_regions.select(train)
    if mask is None or min(mask.shape) < 96:
        return None
    palette = Palette.fit(train, valid, mask)
    seeds = (42, 7)
    broad = surface_coherence.learn_region(train, valid, mask, seeds, False, 42, 9)
    local = surface_coherence.learn_region(train, valid, mask, seeds, True, 42, 3)
    checks = {seed: surface_coherence.combine(broad, local, seed) for seed in seeds}
    changes = {seed: {} for seed in seeds}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            for seed, check in checks.items():
                prior = check(im, np.zeros_like(mask, bool))
                out = palette.refine(im, prior)
                if np.array_equal(prior, out):
                    continue
                truth = (
                    np.zeros_like(mask, bool)
                    if group == "good"
                    else load_mask(root, group, path, mask.shape)
                )
                changes[seed][group + "/" + path.stem] = [
                    count(m, truth) for m in (prior, out)
                ]
    return {
        "limit": palette.limit,
        "retained_limit": palette.retained_limit,
        "controls": controls(palette, valid),
        "changes": changes,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps({r.name: measure(r) for r in args.roots}, allow_nan=False))
