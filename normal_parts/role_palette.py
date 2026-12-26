"""Validate landmark color models on held-out good photos before counting parts."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .area_landmarks import learn_landmarks
from .data import load_normals
from .fine_surface_check import evaluate_detector
from .landmark_support import CenterColor, field
from .landmark_targets import correspondence
from .mass_count import MassCount
from .role_diagnostic import Diagnostic


def per_photo(table, images, centers, radius, *, hard=False):
    # Score the actual quantized lookup table on the same positives and
    # negatives for every candidate. Uniform negatives include some foreground.
    rng = np.random.default_rng(0)
    scores = []
    for image, points in zip(images, centers, strict=True):
        h, w = image.shape[:2]
        offsets = rng.normal(size=(len(points), 128, 2)) * radius * 0.45
        xy = np.int32((points[:, None, :] + offsets).clip([0, 0], [w - 1, h - 1]))
        probs = field(table, image).clip(1e-6, 1 - 1e-6)
        if hard:
            mask = probs > 0.5
            scores.append(1 - mask[xy[..., 1], xy[..., 0]].mean() + mask.mean())
            continue
        scores.append(
            -np.log(probs[xy[..., 1], xy[..., 0]]).mean() - np.log1p(-probs).mean()
        )
    return np.asarray(scores)


def loss(table, images, centers, radius, *, hard=False):
    return float(per_photo(table, images, centers, radius, hard=hard).mean())


def candidates(train, val, rows, held, radius, seed, *, hard=False):
    points = correspondence(rows[:, :-1, :2])
    scale = radius * max(train.shape[1:3]) / 96
    with torch.random.fork_rng(devices=[]):
        tables = [
            CenterColor.learn(train, points, scale, start).table()
            for start in range(seed, seed + 3)
        ]
    tables.append(np.median(tables, axis=0))
    scores = np.stack(
        [per_photo(table, val, held[:, :-1, :2], scale, hard=hard) for table in tables]
    )
    return tables, scores


def choose(train, val, rows, held, radius, seed, *, hard=False, stable=False):
    tables, scores = candidates(train, val, rows, held, radius, seed, hard=hard)
    losses = [float(v.mean()) for v in scores]
    if stable:
        if not hard:
            raise ValueError("Stability check requires decision loss")
        from .palette_uncertainty import decide

        return tables[decide(scores)["selected"]], losses
    return tables[int(np.argmin(losses))], losses


def fit(train, val, rows, held, radius, seed, *, hard=False, stable=False):
    table, losses = choose(
        train, val, rows, held, radius, seed, hard=hard, stable=stable
    )
    model = MassCount.learn(train, val, rows, radius, seed, table=table)
    if model is None:
        model = MassCount.learn(train, val, rows, radius, seed)
        losses.append(None)
    return model, losses


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    root = Path(sys.argv[2])
    train, val = (
        load_normals(root / group / "good") for group in ("train", "validation")
    )
    detector = learn_landmarks(train, seed, refine=True)
    rows, held = (
        np.stack([np.column_stack(detector.locate(im)) for im in images])
        for images in (train, val)
    )
    radius = float(getattr(detector, "radius", 3))
    model, losses = fit(
        train,
        val,
        rows,
        held,
        radius,
        seed,
        hard="--hard" in sys.argv[4:] or "--stable" in sys.argv[4:],
        stable="--stable" in sys.argv[4:],
    )
    record = evaluate_detector(root, Diagnostic(model, train, val))
    record["limits"]["loss"] = losses
    with lzma.open(Path(sys.argv[3]) / f"{seed}.json.xz", "xt") as stream:
        json.dump(record, stream, allow_nan=False)
