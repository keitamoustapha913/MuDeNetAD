"""Measure dense transfer on recurring items with the previous challenge edits."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import read
from .shared_dense_damage import adapt, roughen
from .shared_dense_transfer import sources
from .shared_surface_shading import collect, parts_for, response
from .shared_surface_shapes import cavity, slit


def peaks(scores):
    """Match the interior search region of the surface shading experiment."""
    y, x = np.ogrid[-20:20, -20:20]
    field = np.where(x * x + y * y < 16**2, scores, -np.inf)
    row, col = np.unravel_index(
        field.reshape(len(scores), -1).argmax(1), field.shape[1:]
    )
    return field.max((1, 2)), row * 2, col * 2


def choose_weight(healthy, n, practice):
    """Select the smallest offset weight maximizing accepted correct practice peaks."""
    scores, truth = practice
    best = -1
    selected = 0.0
    for weight in np.linspace(0, 1, 11):
        offset = weight * healthy[:n].mean(0)
        limit = peaks(healthy - offset)[0].max()
        values, y, x = peaks(scores - offset)
        count = np.count_nonzero(
            (values > limit) & (truth[np.arange(len(y)), y, x] > 0)
        )
        if count > best:
            selected, best = weight, count
    return selected


def compare(prefix, healthy, extra, edits, n, practice=None):
    methods = [("raw", 0), ("centered", healthy[:n].mean(0))]
    if practice is not None:
        weight = choose_weight(healthy, n, practice)
        methods.append((f"learned-{weight:.1f}", weight * healthy[:n].mean(0)))
    for name, offset in methods:
        adjusted = {k: (field - offset, mask) for k, (field, mask) in edits.items()}
        yield from measure(
            f"{prefix} {name}", healthy - offset, extra - offset, adjusted
        )


def measure(prefix, healthy, extra, edits):
    limit = peaks(healthy)[0].max()
    alarms = int((peaks(extra)[0] > limit).sum())
    for name, (field, truth) in edits.items():
        probability, y, x = peaks(field)
        inside = truth[np.arange(len(y)), y, x] > 0
        hits = int((inside & (probability > limit)).sum())
        yield f"{prefix} {name} items {len(y)} located {inside.sum()} accepted {hits} clean_alarms {alarms} limit {limit:.4f}"


def evaluate(root, model, seed):
    paths = sorted(root.glob("train/good/*.png"))
    images = np.stack([read(p) for p in paths[:96]])
    valid = np.stack([read(p) for p in sorted(root.glob("validation/good/*.png"))])
    parts = parts_for(images, valid, seed)
    if not parts:
        return
    train = collect(images, parts)
    held = collect(valid, parts)
    extra = collect((read(p) for p in paths[96:]), parts)
    tuned = adapt(model, [im for crops in train.values() for im in crops], seed)
    for name, net in [("frozen", model), ("adapted", tuned)]:
        for role, crops in train.items():
            if role not in held or role not in extra:
                continue
            healthy = response(net, crops + held[role])
            clean = response(net, extra[role])
            edits = {}
            for simulate in (slit, cavity):
                rng = np.random.default_rng(128)
                changed, truth = zip(
                    *(simulate(im, rng) for im in extra[role]), strict=True
                )
                edits[simulate.__name__] = (response(net, changed), np.stack(truth))
            practice = None
            if name == "adapted":
                rng = np.random.default_rng(seed + 200)
                modified, masks = zip(
                    *(roughen(c, rng) for _ in range(2) for c in held[role]),
                    strict=True,
                )
                practice = response(net, modified), np.stack(masks)
            yield from compare(
                f"{root.name} {seed} {name} {role}",
                healthy,
                clean,
                edits,
                len(crops),
                practice,
            )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    target, *others = map(Path, sys.argv[1:])
    for seed in (42, 7):
        for line in evaluate(target, sources([target, *others], target, seed), seed):
            print(line, flush=True)
