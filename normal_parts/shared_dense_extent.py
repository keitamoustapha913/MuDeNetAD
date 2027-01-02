"""Refine empty predictions with learned occupancy along each proposed axis."""

import sys
from functools import partial
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import shared_mobile_rays as rays
from .shared_dense_corruption import study
from .shared_dense_cutout import refine
from .shared_dense_mobile_report import evaluate
from .shared_dense_slots import load_collections
from .shared_dense_spans import align, evaluate_spans, paint
from .shared_mobile_lengths import segments


def learn(gray, compact, space, nt, model, seed):
    rows = [
        segments(im, p, space) for im, p in zip(gray[:nt], compact[:nt], strict=True)
    ]
    labels = align(gray[:nt], rows, space, model.sizes, (1, 1))
    coords, d = rays.grid(space.radius, model.sizes[-1])
    samples = []
    targets = []
    for i, rec in labels.items():
        pts = model.peaks[i][list(rec)]
        samples.extend(rays.sample(gray[i], pts, coords))
        targets.extend((a, model.sizes[c]) for a, c in rec.values())
    net = rays.train(np.stack(samples), np.array(targets), d, space.radius, seed)
    return rays.Rays(net, coords, d, model.sizes, space.radius, len(samples))


def calibrate(profiles, model):
    for margin in np.arange(0, 0.51, 0.05):
        if all(
            rays.extents(p, model.distance, model.sizes, model.radius, margin) is None
            for p in profiles
        ):
            return float(margin)
    return 0.5


def highlight(shape, parts, angles, widths, sizes, r):
    result = np.zeros(shape, bool)
    early = widths < sizes[0] - (sizes[1] - sizes[0]) / 3
    for i, length in enumerate(widths):
        if early.any() and not early[i]:
            continue
        reference = widths[1 - i] if early.any() else length
        target = sizes[int(reference < sizes.mean())]
        part = parts[i].copy()
        part[5] = angles[i]
        result |= paint(
            shape, part, min(target, length), max(target, length), round(r * 0.85)
        )
    return result


def compare(gray, compact, space, nt, model, seed, rows, held, prior):
    network = learn(gray, compact, space, nt, model, seed)

    def predict(i):
        return network.predict(gray[i], rows[i, :2, 3:5])

    if not np.isfinite(rows[:held]).all():
        return
    margin = calibrate([predict(i)[1] for i in range(held)], network)
    cases = {
        i: predict(i + held)
        for i, m in enumerate(prior)
        if not m.any() and np.isfinite(rows[i + held]).all()
    }
    for name, value in [("direct", 0.0), ("calibrated", margin)]:
        out = list(prior)
        for i, (angles, p) in cases.items():
            w = rays.extents(p, network.distance, model.sizes, model.radius, value)
            if w is not None:
                out[i] = highlight(
                    out[i].shape, rows[i + held], angles, w, model.sizes, model.radius
                )
        yield f"extent_{name} margin {value:.2f} examples {network.examples}", out


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    roots = list(map(Path, sys.argv[2:]))
    cols = load_collections(roots)
    for root, train_grid in zip(roots, cols, strict=True):
        extra = sorted(root.glob("train/good/*.png"))[len(train_grid) :]
        for line in evaluate(
            root,
            cols,
            train_grid,
            partial(study, extra=extra, refine=refine),
            seeds=(seed,),
            extension=partial(evaluate_spans, extent=compare),
        ):
            print(line, flush=True)
