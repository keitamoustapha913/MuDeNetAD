"""Learn local damage from simulated changes in surface shading."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import blemish
from .data import load_normals, read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS


def damage(patch, other, rng):
    if rng.random() < 0.25:
        return blemish.corrupt(patch, other, rng)
    n = len(patch)
    y, x = (
        np.indices((n, n), dtype="f")
        - rng.uniform(0.32, 0.68, (2, 1, 1)).astype("f") * n
    )
    angle = rng.uniform(-np.pi, np.pi)
    c, s = np.cos(angle), np.sin(angle)
    radius = rng.uniform(0.09, 0.4) * n
    u = (x * c + y * s) / radius
    v = (y * c - x * s) / max(1.5, radius * rng.uniform(0.08, 1.0))
    rough = cv.resize(
        rng.standard_normal((10, 10)).astype("f"), (n, n), interpolation=cv.INTER_CUBIC
    )
    distance = np.hypot(u, v) + rough * rng.uniform(0.02, 0.23)
    mask = np.float32(distance < 1)
    depth = np.maximum(0, 1 - distance**2) ** rng.uniform(0.25, 1.4)
    depth = cv.GaussianBlur(depth, (7, 7), rng.uniform(0.5, 1.8))
    # A directional light makes one edge bright and the opposite edge dark.
    light = rng.uniform(-np.pi, np.pi)
    dx, dy = cv.spatialGradient(np.uint8(depth * 255))
    slope = (np.cos(light) * dx + np.sin(light) * dy) / 1020
    shade = depth * rng.uniform(-0.72, 0.05) + slope * rng.uniform(0.4, 1.5)
    tint = rng.normal(0, 17, 3)
    texture = rng.standard_normal((n, n)) * rng.uniform(0, 18)
    altered = patch * (1 + shade[..., None]) + depth[..., None] * (
        tint + texture[..., None]
    )
    return np.uint8(altered.clip(0, 255)), mask


def layers(net, mask, im):
    field = blemish.field(net, mask, im)
    texture = blemish.texture(im)
    return [
        cv.blur(z, (w, w)) for z in (field, field + 0.3 * texture) for w in (5, 15, 31)
    ]


def candidates(fields, limits):
    peaks = np.asarray(blemish.peaks(fields))
    scores = (peaks - limits) / np.maximum(1, abs(limits))
    for offset in (0, 3):
        best = offset + scores[offset : offset + 3].argmax()
        if scores[best] <= 0:
            yield None
            continue
        peak = fields[best].argmax()
        yield [blemish.outline(fields[offset + 1], peak, t) for t in (0, -1.5)]


def collect(root, *, generator=damage, seeds=(42, 7)):
    train = load_normals(root / "train/good")
    mask = blemish.region(train)
    if mask is None:
        return None
    return collect_region(root, train, mask, generator=generator, seeds=seeds)


def collect_region(root, train, mask, *, generator=damage, seeds=(42, 7)):
    models = {
        str(seed): blemish.learn(train, mask, seed, damage=generator) for seed in seeds
    }
    del train
    records = {}
    for seed, net in models.items():
        normal = [
            blemish.peaks(layers(net, mask, read(path)))
            for path in sorted(root.glob("validation/good/*.png"))
        ]
        records[seed] = {"limits": blemish.limits_from(normal).tolist(), "images": {}}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            truth = None
            for seed, net in models.items():
                fields = layers(net, mask, im)
                run = records[seed]
                options = list(candidates(fields, np.array(run["limits"])))
                if not any(options):
                    continue
                if truth is None:
                    truth = (
                        np.zeros_like(mask, bool)
                        if group == "good"
                        else load_mask(root, group, path, mask.shape)
                    )
                counts = [
                    None if pair is None else [count(m, truth)[1:] for m in pair]
                    for pair in options
                ]
                run["images"][group + "/" + path.stem] = [
                    int(truth.sum()),
                    blemish.peaks(fields),
                    counts,
                ]
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--plain", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 7])
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {
                p.name: collect(
                    p,
                    generator=blemish.corrupt if args.plain else damage,
                    seeds=args.seeds,
                )
                for p in args.roots
            },
            allow_nan=False,
        )
    )
