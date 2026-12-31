"""Follow fine surface variation along a tracked path between repeated supports."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .logical_scan_check import count
from .paired_links import GROUPS, measure, orientation, read, thumbnail
from .strip import StripNet


def trace(image):
    small = cv.resize(image, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)
    obs = measure(small, thumbnail(image))
    if obs is None:
        return None
    ends, _, strip = obs
    height = strip.sum(0)
    width = np.median(height)
    valid = np.flatnonzero((height >= max(2, 0.65 * width)) & (height <= 1.5 * width))
    if len(valid) < len(height) * 0.55:
        return None
    center = np.array([np.nonzero(strip[:, x])[0].mean() for x in valid])
    path = np.interp(np.arange(len(height)), valid, center)
    center = cv.medianBlur(path.astype("f")[None], 5)[0]
    if np.max(abs(path - center)) > width * 2:
        return None
    center = cv.GaussianBlur(center[None], (11, 1), 2)[0]
    offset = 2 * (round(ends[0, 0]) + 6)
    x = np.arange(len(height) * 2)
    y = np.interp(x, np.arange(len(height)) * 2 + 0.5, center * 2 + 0.5)
    return x + offset, y, width * 2


def sample(image, path, radius):
    x, y, _ = path
    rows = y[:, None] + np.arange(-radius, radius + 1)
    return cv.remap(
        image,
        np.broadcast_to(x[:, None], rows.shape).astype("f"),
        rows.astype("f"),
        cv.INTER_LINEAR,
    )


def straight(path):
    x, y, width = path
    return x, np.linspace(y[0], y[-1], len(x)), width


def fit(train, val, seed):
    with torch.random.fork_rng(devices=[]):
        net = StripNet.learn(seed, train)
        net.calibrate(val)
    return net


def project(active, path, shape):
    x, y, _ = path
    along, across = np.where(active)
    rows = np.rint(y[along]).astype(int) + across - active.shape[1] // 2
    mask = np.zeros(shape, "B")
    mask[rows.clip(0, shape[0] - 1), x[along]] = 1
    return mask


def proposals(net, obs, path, shape):
    values, bins = net.field(obs)
    peaks = [
        float(values[bins == i].max()) if (bins == i).any() else None
        for i in range(len(net.limits))
    ]
    seeds = values > net.limits[bins, None]
    if not seeds.any():
        return None
    _, labels = cv.connectedComponents(np.uint8(values > 0))
    keep = np.isin(labels, np.unique(labels[seeds]))
    mask = project(keep, path, shape)
    return peaks, [cv.dilate(mask, np.ones((w, w), "B")) > 0 for w in (1, 3, 7)]


def localize(net, image, path, radius, previous):
    if previous.any() or path is None:
        return previous
    result = proposals(net, sample(image, path, radius), path, image.shape[:2])
    return previous if result is None else result[1][1]


def evaluate(root, turns, radius, nets, tests):
    result = {
        str(s): {"limits": [m.limits.tolist() for m in pair], "images": {}}
        for s, pair in nets.items()
    }
    for group, file, image, path in tests:
        if path is None:
            continue
        tracks = [straight(path), path]
        patches = [sample(image, p, radius) for p in tracks]
        truth = None
        for seed, pair in nets.items():
            candidates = [
                proposals(net, patch, p, image.shape[:2])
                for net, patch, p in zip(pair, patches, tracks, strict=True)
            ]
            if not any(candidates):
                continue
            if truth is None:
                shape = image.shape[:2][::-1] if turns else image.shape[:2]
                truth = (
                    np.zeros(shape, bool)
                    if group == "good"
                    else load_mask(root, group, file, shape)
                )
            options = [
                None
                if row is None
                else [row[0], [count(np.rot90(m, -turns), truth)[1:] for m in row[1]]]
                for row in candidates
            ]
            result[str(seed)]["images"][group + "/" + file.stem] = [
                int(truth.sum()),
                options,
            ]
    return {"turns": turns, "radius": radius, "runs": result}


def collect(root):
    train = [read(p) for p in sorted(root.glob("train/good/*.png"))]
    found = orientation(np.stack([thumbnail(im) for im in train]))
    if found is None:
        return None
    turns, _ = found
    train = [np.rot90(im, turns) for im in train]
    validation = [
        np.rot90(read(p), turns) for p in sorted(root.glob("validation/good/*.png"))
    ]
    rows = [(im, trace(im)) for im in train + validation]
    if any(p is None for _, p in rows):
        return None
    radius = max(1, round(0.4 * np.median([p[2] for _, p in rows[: len(train)]])))
    nets = {42: [], 7: []}
    for mode in (straight, lambda p: p):
        patches = [sample(im, mode(p), radius) for im, p in rows]
        for seed, pair in nets.items():
            pair.append(fit(patches[: len(train)], patches[len(train) :], seed))

    def tests():
        for group in GROUPS:
            for file in sorted((root / "test" / group).glob("*.png")):
                image = np.rot90(read(file), turns)
                yield group, file, image, trace(image)

    return evaluate(root, turns, radius, nets, tests())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps({r.name: collect(r) for r in args.roots}, allow_nan=False))
