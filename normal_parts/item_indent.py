"""Recognize local changes in surface depth from simulated indentations."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import item_detail as items
from .data import load_normals, read
from .logical_scan_check import count
from .pose_shortfall import SEEDS
from .role_vacancy_check import GROUPS


def indent(tile, rng):
    n = len(tile)
    y, x = np.indices((n, n), dtype="f")
    angle, theta = rng.uniform(-np.pi, np.pi, 2)
    radius = rng.uniform(0, n * 0.34)
    u = x - n / 2 - radius * np.cos(angle)
    v = y - n / 2 - radius * np.sin(angle)
    a = rng.uniform(4, 14)
    b = a * rng.uniform(0.35, 1)
    p = (u * np.cos(theta) + v * np.sin(theta)) / a
    q = (v * np.cos(theta) - u * np.sin(theta)) / b
    rough = cv.resize(
        rng.standard_normal((16, 16)).astype("f"), (n, n), interpolation=cv.INTER_CUBIC
    )
    dist = np.maximum(0, np.sqrt(p * p + q * q) + rough * rng.uniform(0.02, 0.18))
    mask = (dist < 1).astype("f")
    depth = np.sqrt((1 - dist**2).clip(0))
    tilt = rng.uniform(-np.pi, np.pi)
    light = (p * np.cos(tilt) + q * np.sin(tilt)) * rng.uniform(0.1, 0.8)
    shift = depth * rng.uniform(-0.7, 0.7)
    moved = cv.remap(
        tile, (x + u * shift).astype("f"), (y + v * shift).astype("f"), cv.INTER_LINEAR
    ).astype("f")
    inside = moved * (1 + light - depth * rng.uniform(0.35, 0.98))[..., None]
    inside += rng.normal(0, rng.uniform(0, 14), (n, n, 1)) + rng.uniform(-14, 14, 3)
    delta = (inside.clip(0, 255) - tile) * mask[..., None]
    out = tile + cv.GaussianBlur(delta, (7, 7), rng.uniform(0.5, 1.5))
    return out.clip(0, 255).astype("B"), mask


def field(nets, bank, n):
    return np.mean([items.dep.fields(net, bank, n) for net in nets], axis=0)


def learn(root):
    train = load_normals(root / "train/good")
    return fit(banks(train, load_normals(root / "validation/good")))


def banks(train, valid):
    for cell, params in items.discover(train):
        bank, frames = items.crops(train, cell, params)
        val, vframes = items.crops(valid, cell, params)
        if np.isfinite(frames).all() and np.isfinite(vframes).all():
            yield cell, params, bank, val


def fit(groups):
    models = []
    for cell, params, bank, val in groups:
        nets = [items.dep.injury.fit(bank, s, corrupt=indent) for s in SEEDS]
        scores = field(nets, val, params[0])
        limit = max(items.dep.injury.strongest(row)[0] for row in scores)
        models.append((cell, params, nets, limit))
    return models


def masks(scores, frames, limit, shape):
    for row, fs in zip(scores, frames, strict=True):
        strength, index = items.dep.injury.strongest(row)
        if strength > limit and np.isfinite(fs).all():
            yield items.dep.outline(row, index, fs, shape)
        else:
            yield np.zeros(shape, bool)


def propose(images, models):
    out = np.zeros(images.shape[:3], bool)
    for cell, params, nets, limit in models:
        bank, frames = items.crops(images, cell, params)
        scores = field(nets, bank, params[0])
        out |= np.stack(list(masks(scores, frames, limit, images.shape[1:3])))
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
        p for group in GROUPS for p in sorted((root / "test" / group).glob("*.png"))
    ]
    for start in range(0, len(paths), 32):
        batch = paths[start : start + 32]
        images = np.stack([read(p) for p in batch])
        for path, mask in zip(batch, propose(images, models), strict=True):
            if not mask.any():
                continue
            group = path.parent.name
            truth = (
                np.zeros_like(mask)
                if group == "good"
                else load_mask(root, group, path, mask.shape)
            )
            data[group + "/" + path.stem] = count(mask, truth)
    return [[m[-1] for m in models], data]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: record(r) for r in parser.parse_args().roots}, allow_nan=False
        )
    )
