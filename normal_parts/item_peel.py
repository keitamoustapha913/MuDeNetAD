"""Learn missing surface material and choose outline extent on held-out simulations."""

import argparse
import json
import logging
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import item_indent as indent
from . import site_depression as surface


def peel(tile, rng):
    n = len(tile)
    y, x = np.indices((n, n), dtype="f")
    cx, cy = n * (0.5 + rng.uniform(-0.25, 0.25, 2))
    t = rng.uniform(-np.pi, np.pi)
    c, s = np.cos(t), np.sin(t)
    u = (x - cx) * c + (y - cy) * s
    v = -(x - cx) * s + (y - cy) * c
    length = rng.uniform(5, 16)
    width = length * rng.uniform(0.35, 1)
    noise = cv.resize(
        rng.standard_normal((24, 24)).astype("f"), (n, n), interpolation=cv.INTER_CUBIC
    )
    d = np.hypot(u / length, v / width) + rng.uniform(0.04, 0.18) * noise
    inside = (d < 1).astype("f")
    rim = (d > 0.73) & (d < 1)
    color = cv.getRectSubPix(tile, (5, 5), (float(cx), float(cy))).mean((0, 1))
    color = color * rng.uniform(0.55, 1.3) + rng.uniform(-38, 38, 3)
    exposed = color + (tile.astype("f") - color) * rng.uniform(0.05, 0.4)
    exposed += rim[..., None] * rng.uniform(-45, 45)
    exposed += rng.normal(0, rng.uniform(0, 20), (n, n, 1))
    change = (exposed.clip(0, 255) - tile) * inside[..., None]
    return np.uint8(
        np.clip(tile + cv.GaussianBlur(change, (5, 5), rng.uniform(0.4, 0.9)), 0, 255)
    ), inside


def component(field, y, x, cutoff):
    _, cc = cv.connectedComponents(np.uint8(field > cutoff))
    return (cc == cc[y, x]) & (cc[y, x] != 0)


def calibrate(nets, bank, seed=42):
    rng = np.random.default_rng(seed)
    edited, targets = zip(*(peel(tile, rng) for tile in bank))
    scores = indent.field(nets, np.stack(edited), 1)
    drops = np.arange(1, 11, dtype="f")
    totals = np.zeros(len(drops))
    for row, target in zip(scores, targets, strict=True):
        peak, (_, y, x) = surface.injury.strongest(row)
        truth = cv.resize(target, (48, 48), interpolation=cv.INTER_AREA)
        for i, d in enumerate(drops):
            mask = component(row[0], y, x, peak - d)
            totals[i] += 2 * truth[mask].sum() / (mask.sum() + truth.sum())
    return float(drops[totals.argmax()]), (totals / len(scores)).tolist()


def learn(root):
    train = indent.load_normals(root / "train/good")
    models = []
    for cell, params in indent.items.discover(train):
        bank, frames = indent.items.crops(train, cell, params)
        val, vframes = indent.items.crops(
            indent.load_normals(root / "validation/good"), cell, params
        )
        if not (np.isfinite(frames).all() and np.isfinite(vframes).all()):
            continue
        nets = [surface.injury.fit(bank, s, corrupt=peel) for s in indent.SEEDS]
        limits = [
            max(
                surface.injury.strongest(row)[0]
                for row in indent.field(nets, tiles, params[0])
            )
            for tiles in (bank, val)
        ]
        drop, curve = calibrate(nets, val)
        logging.getLogger(__name__).info(
            "Outline Dice on fresh synthetic edits %s",
            calibrate(nets, val, seed=159)[1],
        )
        models.append((cell, params, nets, limits, drop, curve))
    return models


def project(row, frames, limit, drop, shape):
    peak, (obj, y, x) = surface.injury.strongest(row)
    if peak <= limit or not np.isfinite(frames).all():
        return np.zeros(shape, bool)
    mask = component(row[obj], y, x, peak - drop)
    f = frames[obj].copy()
    f[:, :2] *= 4 / 3
    return cv.warpAffine(np.uint8(mask), f, shape[::-1]) > 0


def propose(images, models):
    out = np.zeros(images.shape[:3], bool)
    for cell, params, nets, limits, drop, _ in models:
        bank, frames = indent.items.crops(images, cell, params)
        scores = indent.field(nets, bank, params[0])
        for dest, row, fs in zip(out, scores, frames, strict=True):
            dest |= project(row, fs, max(limits), drop, dest.shape)
    return out


def predict(image, prior, models):
    if prior.any() or not models:
        return prior
    return propose(image[None], models)[0]


def record(root):
    models = learn(root)
    if not models:
        return None
    data = {}
    paths = [
        p
        for group in indent.GROUPS
        for p in sorted((root / "test" / group).glob("*.png"))
    ]
    for start in range(0, len(paths), 32):
        batch = paths[start : start + 32]
        images = np.stack([indent.read(p) for p in batch])
        for path, mask in zip(batch, propose(images, models), strict=True):
            if mask.any():
                group = path.parent.name
                truth = (
                    np.zeros_like(mask)
                    if group == "good"
                    else indent.load_mask(root, group, path, mask.shape)
                )
                data[group + "/" + path.stem] = indent.count(mask, truth)
    return [[max(m[3]) for m in models], data], [m[3:] for m in models]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    logging.basicConfig(level=logging.INFO)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: record(r) for r in parser.parse_args().roots}, allow_nan=False
        )
    )
