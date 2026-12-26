"""Find obstructed openings without relying on a successful component match."""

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
from .local_break import difficult, reduce


def openings(image, level):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    dark = np.uint8(gray <= level)
    dark = cv.morphologyEx(dark, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, labels, stats, centers = cv.connectedComponentsWithStats(dark)
    for i in (
        np.flatnonzero((stats[1:, 4] >= 16) & (stats[1:, 4] < gray.size * 0.02)) + 1
    ):
        x, y, w, h, area = stats[i]
        if (
            x * y == 0
            or x + w >= gray.shape[1]
            or y + h >= gray.shape[0]
            or area < 0.45 * w * h
        ):
            continue
        yield centers[i], area, np.uint8(labels[y : y + h, x : x + w] == i), (x, y)


def discover(images, *, repeated=False):
    sample = np.stack([cv.cvtColor(im[::5, ::5], cv.COLOR_BGR2GRAY) for im in images])
    level = cv.threshold(sample.reshape(-1, 1), 0, 1, cv.THRESH_OTSU)[0]
    rows = [list(openings(im, level)) for im in images]
    areas = np.array([v[1] for row in rows for v in row])
    if len(areas) < len(images):
        return None
    # Prefer the size band recurring on the most different training photos.
    candidates = np.geomspace(16, areas.max(), 32)
    coverage = np.array(
        [
            [sum(0.65 * a <= v[1] <= 1.5 * a for v in row) for a in candidates]
            for row in rows
        ]
    )
    frequency = np.mean(coverage > 0, axis=0)
    if repeated:
        frequency *= np.median(coverage, axis=0)
    best = np.argmax(frequency * np.sqrt(candidates))
    if (coverage[:, best] > 0).mean() < 0.5:
        return None
    scale = candidates[best]
    samples = [
        (i, *v)
        for i, row in enumerate(rows)
        for v in row
        if 0.65 * scale <= v[1] <= 1.5 * scale
    ]
    return samples


def sample(images, entry, rng, active):
    i, center, _area, mask, offset = entry
    transform = cv.getRotationMatrix2D(
        tuple(center), rng.uniform(0, 360), rng.uniform(0.9, 1.1)
    )
    transform[:, 2] += rng.uniform(19, 45, 2) - center
    tile = cv.warpAffine(images[i], transform, (64, 64), borderMode=cv.BORDER_REFLECT)
    if not active:
        return tile, np.zeros((64, 64), "f")
    transform[:, 2] += transform[:, :2] @ offset
    target = cv.warpAffine(mask.astype("f"), transform, (64, 64))
    src = images[rng.integers(len(images))]
    light = cv.cvtColor(tile, cv.COLOR_BGR2GRAY)
    # Copy material from near the opening or a different normal photo.
    if rng.random() < 0.5:
        positions = np.argwhere(light > np.percentile(light, 85))
        if len(positions):
            y, x = positions[rng.integers(len(positions))]
            src = cv.getRectSubPix(tile, (64, 64), (float(x), float(y)))
    if src.shape != tile.shape:
        y, x = rng.integers(np.array(src.shape[:2]) - 63)
        src = src[y : y + 64, x : x + 64]
    paint = src.astype("f") * rng.uniform(0.25, 1) + rng.uniform(10, 110)
    alpha = cv.GaussianBlur(target, (5, 5), rng.uniform(0.3, 1))[..., None]
    return np.uint8(tile * (1 - alpha) + paint.clip(0, 255) * alpha), target


def train_net(images, samples, seed, steps, *, mine=False, sampler=sample):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = SurfaceNet().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    hard = []
    for step in range(steps):
        if mine and step and step % 80 == 0:
            hard = difficult(net, images, rng)
        if step == 4 * steps // 5:
            opt.param_groups[0]["lr"] = 0.0006
        batch = []
        for j, k in enumerate(rng.integers(len(samples), size=16)):
            if j % 4 == 0:
                im = images[rng.integers(len(images))]
                y, x = rng.integers(np.array(im.shape[:2]) - 63)
                if hard and j != 0:
                    _, idx, center = hard[rng.integers(len(hard))]
                    im = images[idx]
                    y, x = (center - rng.integers(16, 48, 2)).clip(
                        0, np.array(im.shape[:2]) - 64
                    )
                batch.append((im[y : y + 64, x : x + 64], np.zeros((64, 64), "f")))
            else:
                batch.append(sampler(images, samples[k], rng, j % 3 != 0))
        x, y = map(np.stack, zip(*batch, strict=True))
        logits = net(torch.from_numpy(x))
        loss = F.binary_cross_entropy_with_logits(
            logits, F.avg_pool2d(torch.from_numpy(y), 2), pos_weight=torch.tensor(3.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


class OpeningScan(FragmentSearch):
    @classmethod
    def learn(cls, train, val, seed, steps=800, *, mine=False, repeated=False):
        images = [reduce(im) for im in train]
        samples = discover(images, repeated=repeated)
        if samples is None:
            return None
        with torch.random.fork_rng(devices=[]):
            net = train_net(images, samples, seed, steps, mine=mine)
        model = cls(net, 0.625)
        for group, ims in (("train", train), ("val", val)):
            model.limits[group] = np.max(
                [model.score(im)[1] for im in ims], axis=0
            ).tolist()
        model.count = len(samples)
        model.median = float(np.median([s[2] for s in samples]))
        return model


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    root = Path(sys.argv[2])
    model = OpeningScan.learn(
        *(load_normals(root / group / "good") for group in ("train", "validation")),
        seed,
        mine="--mine" in sys.argv[4:],
        repeated="--repeated" in sys.argv[4:],
    )
    if model is None:
        raise ValueError("No recurring openings")
    report = evaluate_detector(root, model)
    report["training"] = {"count": model.count, "median": model.median}
    with lzma.open(Path(sys.argv[3]) / f"{seed}.json.xz", "xt") as stream:
        json.dump(report, stream, allow_nan=False)
