"""Compare occupancy proposals, edge refinement and stability under simulated glare."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import read
from .shared_free_space_report import evaluate
from .shared_occupancy_net import Occupancy, gray


def glare(g, rng, width, strength):
    y, x = np.ogrid[: g.shape[0], : g.shape[1]]
    cx, cy = rng.random(2) * g.shape[::-1]
    theta = rng.uniform(0, np.pi)
    dist = (x - cx) * np.cos(theta) + (y - cy) * np.sin(theta)
    return np.clip(g + strength * np.exp(-0.5 * (dist / width) ** 2), 0, 255).astype(
        "B"
    )


def glare_report(root, seed, model, valid):
    rng = np.random.default_rng(42)
    rows = {}
    r = model.review
    for image in valid:
        g = gray(image)
        before = model.masks(g)
        after = model.masks(glare(g, rng, 2 * r.width, 2 * r.cut))
        for name, mask in before.items():
            a = mask & r.area
            b = after[name] & r.area
            rows.setdefault(name, []).append([a.sum(), b.sum(), (a ^ b).sum()])
    for name, row in rows.items():
        print(
            seed,
            root.name,
            "glare",
            name,
            *[f"{v:.2f}" for v in np.mean(row, axis=0)],
            flush=True,
        )


def report(root, seed, cache=None, save=None, *, others=()):
    train = [read(p) for p in sorted(root.glob("train/good/*.png"))[:96]]
    valid = [read(p) for p in sorted(root.glob("validation/good/*.png"))]
    review = Occupancy.learn(train, valid, seed)
    if review is None:
        print(seed, root.name, "ineligible", flush=True)
        return
    glare_report(root, seed, review, valid)
    evaluate(root, seed, train, valid, others, cache, save, review.options, "previous")


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[2:]))
    if len(roots) != 5 or len(set(roots)) != 5:
        raise ValueError("Provide five distinct roots in evaluation order")
    for root in roots:
        report(root, int(sys.argv[1]), others=[r for r in roots if r != root])
