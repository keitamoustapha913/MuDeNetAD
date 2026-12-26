"""Simulate chips and loss of surface texture using aligned normal backgrounds."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from .data import load_normals
from .discontinuity import SurfaceNet
from .fine_surface_check import evaluate_detector
from .fragment_search import FragmentSearch


def reduce(image):
    return cv.resize(image, None, fx=0.625, fy=0.625, interpolation=cv.INTER_AREA)


def damage(crop, background, rng, *, smooth):
    n = len(crop)
    light = cv.cvtColor(crop, cv.COLOR_BGR2GRAY).astype("f")
    dark = cv.cvtColor(background, cv.COLOR_BGR2GRAY).astype("f")
    delta = light - dark
    # Position changes where a normal object differs from the estimated background.
    y, x = np.where(delta > max(25, delta.max() * 0.4))
    if not len(y):
        return crop, np.zeros_like(light)
    j = rng.integers(len(y))
    radius = rng.uniform(5, 19)
    theta = rng.uniform(-np.pi, np.pi)
    v, u = np.ogrid[:n, :n]
    a = (u - x[j]) * np.cos(theta) + (v - y[j]) * np.sin(theta)
    b = (v - y[j]) * np.cos(theta) - (u - x[j]) * np.sin(theta)
    edge = cv.resize(
        rng.standard_normal((7, 7)).astype("f"), (n, n), interpolation=cv.INTER_CUBIC
    )
    support = (a / radius) ** 2 + (
        b / (radius * rng.uniform(0.35, 1))
    ) ** 2 < 1 + 0.25 * edge
    if smooth:
        support &= (
            cv.morphologyEx(
                np.uint8(delta > 25), cv.MORPH_CLOSE, np.ones((5, 5), np.uint8)
            )
            > 0
        )
        blur = cv.GaussianBlur(crop, (13, 13), rng.uniform(1.4, 4))
        surface = blur * rng.uniform(0.4, 1.3) + rng.uniform(-20, 60)
        surface += rng.normal(0, rng.uniform(1, 14), (n, n, 1))
        target = support.astype("f")
    else:
        surface = (
            background.astype("f") + rng.uniform(-12, 12) + rng.normal(0, 2, (n, n, 1))
        )
        target = support * np.clip((delta - 12) / 32, 0, 1)
    alpha = cv.GaussianBlur(np.float32(support), (5, 5), rng.uniform(0.3, 1.2))[
        ..., None
    ]
    return np.uint8(crop * (1 - alpha) + surface.clip(0, 255) * alpha), target


def difficult(model, images, rng):
    # Mine from training data only, keeping batch normalization frozen.
    model.eval()
    points = []
    for k in rng.choice(len(images), min(64, len(images)), replace=False):
        values = model.raw(images[k])
        y, x = np.unravel_index(values.argmax(), values.shape)
        points.append((float(values[y, x]), k, np.array([2 * y, 2 * x])))
    model.train()
    return sorted(points, key=lambda row: row[0], reverse=True)[:16]


def fit(images, seed, steps, mixed, *, mine=False):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = SurfaceNet().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    bg = np.median(images[:: max(1, len(images) // 64)], axis=0).astype("uint8")
    points = []
    for im in images:
        diff = im[:, :, 1].astype("f") - bg[:, :, 1]
        points.append(np.argwhere(diff > max(25, diff.max() * 0.4)))
    hard = []
    for step in range(steps):
        if mine and step and step % 100 == 0:
            hard = difficult(model, images, rng)
        if step == 4 * steps // 5:
            opt.param_groups[0]["lr"] = 0.0006
        batch = []
        for j, k in enumerate(rng.integers(len(images), size=16)):
            high = np.array(bg.shape[:2]) - 64
            y, x = rng.integers(high + 1)
            if j % 4 and len(points[k]):
                y, x = (
                    points[k][rng.integers(len(points[k]))] - rng.integers(16, 48, 2)
                ).clip(0, high)
            if hard and j in (0, 6, 12):
                _, k, center = hard[rng.integers(len(hard))]
                y, x = (center - rng.integers(16, 48, 2)).clip(0, high)
            crop = images[k, y : y + 64, x : x + 64]
            if j % 3:
                item = damage(
                    crop, bg[y : y + 64, x : x + 64], rng, smooth=mixed and j % 2 == 1
                )
            else:
                item = crop, np.zeros((64, 64), "f")
            batch.append(item)
        x, y = map(np.stack, zip(*batch, strict=True))
        logits = model(torch.from_numpy(x))
        loss = F.binary_cross_entropy_with_logits(
            logits, F.avg_pool2d(torch.from_numpy(y), 2), pos_weight=torch.tensor(4.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


class LocalBreak(FragmentSearch):
    @classmethod
    def learn(cls, train, val, seed, *, mixed=True, steps=1100, mine=False):
        with torch.random.fork_rng(devices=[]):
            net = fit(
                np.stack([reduce(im) for im in train]), seed, steps, mixed, mine=mine
            )
        model = cls(net, 0.625)
        for group, images in (("val", val), ("train", train)):
            model.limits[group] = np.max(
                [model.score(im)[1] for im in images], axis=0
            ).tolist()
        return model


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    root = Path(sys.argv[2])
    model = LocalBreak.learn(
        *(load_normals(root / group / "good") for group in ("train", "validation")),
        seed,
        mixed="--erase" not in sys.argv[4:],
        mine="--mine" in sys.argv[4:],
    )
    if "--save" in sys.argv[4:]:
        torch.save(model.net.state_dict(), Path(sys.argv[3]) / f"{seed}.pt")
    report = evaluate_detector(root, model)
    with lzma.open(Path(sys.argv[3]) / f"{seed}.json.xz", "xt") as stream:
        json.dump(report, stream, allow_nan=False)
