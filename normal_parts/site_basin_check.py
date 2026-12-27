"""Refit local surface outlines and compare against brightness-based regions."""

import sys
from dataclasses import replace
from functools import partial
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals, read
from .extent_mass_results import read as archive
from .site_basin import PRIMARY, REPEAT, fit, outline
from .site_bruise_check import recount
from .site_film import views
from .site_pit import Pits, landmarks
from .site_pit import outline as prior
from .site_valley import attach, examples
from .site_valley import fit as fit_pairs
from .site_valley_check import train_pool


def validation(cubes, seed):
    """Use irregular polygons on held-out crops, with the same center supplied to both methods."""
    rng = np.random.default_rng(seed)
    for crop in cubes:
        x, y = rng.integers(24, 72, 2)
        theta = np.arange(12) * np.pi / 6
        radii = rng.uniform(4, 13) * rng.uniform(0.65, 1.35, 12)
        coords = np.stack([x + radii * np.cos(theta), y + radii * np.sin(theta)], 1)
        truth = np.zeros(crop.shape[:2], "B")
        cv.fillPoly(truth, [np.rint(coords).astype("i")], 1)
        strength = cv.GaussianBlur(truth.astype("f"), (9, 9), rng.uniform(0.5, 2))
        image = crop * (1 - rng.uniform(0.25, 0.85) * strength[:, :, None])
        yield np.uint8(image), (int(x), int(y)), truth > 0


def benchmark(cubes, methods):
    scores = {name: [] for name in methods}
    for crop, xy, truth in validation(cubes, 707):
        for name, method in methods.items():
            mask = method(crop, xy, np.array([47.5, 47.5]), 48, truth.shape)
            scores[name].append(200 * (truth & mask).sum() / (truth.sum() + mask.sum()))
    return {k: float(np.mean(v)) for k, v in scores.items()}


def counts(review, methods, root):
    models = {
        k: replace(review, inspector=replace(review.inspector, segment=v))
        for k, v in methods.items()
    }
    rows = {k: {} for k in models}
    for path in sorted(root.glob("test/*/*.png")):
        image = read(path)
        for tag, model in models.items():
            mask = model.options(image)["review"]
            if mask.any():
                rows[tag].update(recount([path], root, [mask]))
    return rows


def compare(root, train, val, model, pool):
    a, b = [views(model, images)[1].reshape(-1, 96, 96, 3) for images in (train, val)]
    methods = {"previous": prior}
    for name, seeds in [("primary", PRIMARY), ("repeat", REPEAT)]:
        methods[name] = partial(outline, nets=[fit(a, s) for s in seeds])
    print("polygon validation", benchmark(b, methods), flush=True)
    records = {}
    for seed in (42, 7):
        x, _, y = examples(pool, seed)
        review = attach(
            Pits.train_on(model, train, val, seed), train, val, fit_pairs(x, y, seed)
        )
        records[str(seed)] = counts(review, methods, root)
        print(seed, records[str(seed)], flush=True)
    return records


def collect(roots):
    pool = train_pool(roots[1:])
    data = {}
    for root in roots:
        train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
        model = landmarks(train, val)
        print(root.name, model is not None, flush=True)
        data[root.name] = (
            None if model is None else compare(root, train, val, model, pool)
        )
    return data


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    if collect([Path(v) for v in sys.argv[1:]]) != archive("site_basin"):
        raise ValueError("Different spot outlines")
