"""Evaluate artificial color marks on healthy test photos across collections."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import site_color_pair as pairs
from . import site_color_prediction as prediction
from .data import load_normals, read
from .five_product_audit import COUNTS


def tint(im, rng):
    h, w = im.shape[:2]
    angle = np.arange(12) * np.pi / 6
    radius = rng.uniform(7, 28) * rng.uniform(0.65, 1.35, 12)
    center = rng.uniform([40, 40], [w - 40, h - 40])
    points = center + np.column_stack([np.cos(angle), np.sin(angle)]) * radius[:, None]
    mask = np.zeros((h, w), "B")
    cv.fillPoly(mask, [np.int32(points)], 1)
    opacity = rng.uniform(0.35, 0.95)
    color = rng.uniform(0, 255, 3)
    result = im.copy()
    result[mask > 0] = np.rint((1 - opacity) * im[mask > 0] + opacity * color)
    return result, mask


def compare(image, prior, models, seed):
    baseline, proposed = models
    return [
        pairs.options(baseline, seed, image, prior)[-1],
        *prediction.options(proposed, seed, image, prior),
    ]


def probe(images, models, seeds, rng):
    rows = {s: [] for s in seeds}
    for image in images:
        alt, truth = tint(image, rng)
        empty = np.zeros_like(truth, bool)
        for s in seeds:
            good = compare(image, empty, models, s)
            marked = compare(alt, empty, models, s)
            rows[s].append(
                [
                    (int(g.any()), 200 * (m * truth).sum() / (m.sum() + truth.sum()))
                    for g, m in zip(good, marked, strict=True)
                ]
            )
    return {s: np.asarray(v) for s, v in rows.items()}


def report(name, s, values):
    print(
        name,
        s,
        len(values),
        "healthy alarms",
        values[:, :, 0].sum(0).astype(int),
        "overlaps",
        np.count_nonzero(values[:, :, 1], axis=0),
        "mean Dice",
        values[:, :, 1].mean(0).round(2),
        flush=True,
    )


def run(roots, seeds):
    if len(roots) != len(COUNTS) or {r.name for r in roots} != COUNTS.keys():
        raise ValueError("Supply the five collections once each")
    rng = np.random.default_rng(59)
    all_rows = {s: [] for s in seeds}
    for root in roots:
        bank = pairs.reference(
            load_normals(root / "train/good"), load_normals(root / "validation/good")
        )
        models = pairs.fit_reference(bank, seeds), prediction.learn(bank, seeds)
        del bank
        paths = sorted((root / "test/good").glob("*.png"))
        if len(paths) != COUNTS[root.name][0]:
            raise ValueError(f"Incomplete healthy test split at {root}")
        result = probe((read(p) for p in paths), models, seeds, rng)
        for s, values in result.items():
            report(root.name, s, values)
            all_rows[s].append(values)
    for s, rows in all_rows.items():
        report("all", s, np.concatenate(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=5, type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 7])
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    run(**vars(parser.parse_args()))
