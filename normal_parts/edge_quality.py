"""Estimate local outline extension precision on partially hidden good objects."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import load_normals
from .outline_edges import refine
from .patch_balance_results import read
from .warning_cache import score, verified_masks


def regions(image, mask, width, *, trim=False):
    result = refine(image, mask, width)
    total = mask.sum()
    if trim:
        mask, result = ~mask, ~result
    if not (result & ~mask).any():
        return
    _, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(result & ~mask))
    dist = cv.distanceTransform(np.uint8(~mask), cv.DIST_L2, 5)
    lum = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f") / 255
    kernel = np.ones((3, 3), np.uint8)
    gradient = cv.dilate(lum, kernel) - cv.erode(lum, kernel)
    for j in range(1, len(stats)):
        x, y, w, h, area = stats[j]
        box = np.s_[max(0, y - 1) : y + h + 1, max(0, x - 1) : x + w + 1]
        part = labels[box] == j
        ring = (cv.dilate(np.uint8(part), kernel) > 0) & ~part
        inside = ring & mask[box]
        outside = ring & ~mask[box]
        if not inside.any() or not outside.any():
            continue
        d = dist[box][part] / width
        features = [
            np.log1p(area),
            np.log1p(total),
            width,
            area / total,
            d.mean(),
            d.max(),
            (d >= 1 - 1 / width).mean(),
            area / (w * h),
        ]
        for selected in (part, inside, outside):
            level = lum[box][selected]
            features.extend(
                [
                    level.mean(),
                    level.std(),
                    gradient[box][selected].mean(),
                    selected.sum() / area,
                ]
            )
        yield box, part, features


def examples(train, seed, *, trim=False):
    rng = np.random.default_rng(seed)
    sample = np.stack([cv.cvtColor(im[::5, ::5], cv.COLOR_BGR2GRAY) for im in train])
    level = cv.threshold(sample.reshape(-1, 1), 0, 1, cv.THRESH_OTSU)[0]
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9))
    for image in train:
        bright = np.uint8(cv.cvtColor(image, cv.COLOR_BGR2GRAY) > level)
        _, labels, stats, _ = cv.connectedComponentsWithStats(
            cv.morphologyEx(bright, cv.MORPH_CLOSE, kernel)
        )
        possible = np.flatnonzero(
            (stats[:, 4] > labels.size * 0.001) & (stats[:, 4] < labels.size * 0.05)
        )
        for i in rng.permutation(possible[possible > 0])[:3]:
            x, y, w, h, _ = stats[i]
            margin = 48
            box = np.s_[
                max(0, y - margin) : y + h + margin, max(0, x - margin) : x + w + margin
            ]
            truth = labels[box] == i
            dist = cv.distanceTransform(
                np.uint8(truth), cv.DIST_L2, 5
            ) - cv.distanceTransform(np.uint8(~truth), cv.DIST_L2, 5)
            field = cv.resize(
                rng.standard_normal((6, 6)).astype("f"),
                truth.shape[::-1],
                interpolation=cv.INTER_CUBIC,
            )
            prompt = dist > rng.uniform(-4, 6) + field * rng.uniform(0, 7)
            width = int(rng.choice([3, 7, 14]))
            for window, part, features in regions(image[box], prompt, width, trim=trim):
                yield features, (truth[window][part] ^ trim).mean(), part.sum()


def learn(train, seed, *, trim=False):
    inputs, targets, areas = map(
        np.float32, zip(*examples(train, seed, trim=trim), strict=True)
    )
    mean = inputs.mean(0)
    scale = inputs.std(0).clip(1e-4)
    x = torch.from_numpy((inputs - mean) / scale)
    y = torch.from_numpy(targets)
    weights = torch.from_numpy(areas**0.5)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(x.shape[1], 32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(180):
            loss = F.binary_cross_entropy_with_logits(net(x)[:, 0], y, weight=weights)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return net.eval(), mean, scale, len(x)


@torch.no_grad()
def proposals(model, image, mask, width, *, trim=False):
    net, mean, scale, _ = model
    results = {q: mask.copy() for q in (0.5, 0.75, 0.9)}
    for window, part, features in regions(image, mask, width, trim=trim):
        p = (
            net(torch.from_numpy((np.float32(features) - mean) / scale))
            .sigmoid()
            .item()
        )
        for q, m in results.items():
            if p > q:
                if trim:
                    m[window] &= ~part
                else:
                    m[window] |= part
    return results


def run(root, cache, seed, *, trim=False):
    model = learn(load_normals(root / "train/good"), int(seed), trim=trim)
    base = read(Path("normal_parts_spatial_tip_live.json.xz"))[seed]
    rows = {}
    for key, image, mask, truth in verified_masks(root, cache, seed, base):
        rows[key] = {}
        if mask.any():
            for width in (3, 7, 14):
                for q, m in proposals(model, image, mask, width, trim=trim).items():
                    rows[key][f"{width}_{q}"] = score(m, truth)
    return {"examples": model[-1], "images": rows}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    result = run(
        Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], trim="--trim" in sys.argv[5:]
    )
    with lzma.open(sys.argv[4], "xt") as stream:
        json.dump(result, stream, allow_nan=False)
