"""Choose between recurring regions by learning to distinguish edited patches."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .data import load_normals
from .materials import compartments


def split(patch, other, rng):
    n = len(patch)
    y, x = (
        np.indices((n, n), dtype="f") - rng.uniform(0.3, 0.7, (2, 1, 1)).astype("f") * n
    )
    angle = rng.uniform(-np.pi, np.pi)
    c, s = np.float32([np.cos(angle), np.sin(angle)])
    length = rng.uniform(0.1, 0.43) * n
    width = rng.uniform(0.9, length * 0.45)
    u = (x * c + y * s) / length
    bend = cv.resize(
        rng.standard_normal((1, 10)).astype("f"), (n, 1), interpolation=cv.INTER_CUBIC
    )
    wobble = cv.remap(bend, (u + 1) * ((n - 1) / 2), np.zeros_like(u), cv.INTER_LINEAR)
    v = (
        y * c
        - x * s
        + rng.uniform(-0.4, 0.4) * length * u**2
        + wobble * rng.uniform(0, 1.8)
    )
    radius = width * np.maximum(0, 1 - u * u) ** rng.uniform(0.4, 1.5)
    inside = (abs(v) < radius).astype("f")
    rim = np.exp(-(((v - radius) / (0.8 + width * 0.25)) ** 2)) * np.maximum(
        0, 1 - u * u
    )
    fill = patch.astype("f") * rng.uniform(0.18, 0.8) + rng.uniform(-20, 20, 3)
    if rng.random() < 0.4:
        fill = patch.mean((0, 1)) + rng.uniform(-60, 100, 3)
    diff = (fill - patch) * inside[..., None] + rim[..., None] * rng.uniform(12, 120)
    blur = cv.GaussianBlur(diff, (9, 9), rng.uniform(0.45, 1.8))
    return np.uint8(np.clip(patch + blur, 0, 255)), np.maximum(inside, rim).astype("f")


def encode(images):
    # Local colour and intensity differences at three spatial scales.
    rows = []
    for im in images:
        a = im.astype("f")
        layers = [a / 128 - 1]
        for k in (3, 9, 23):
            d = a - cv.blur(a, (k, k))
            layers.extend((d / 32, cv.blur(abs(d), (k, k)) / 16))
        rows.append(np.dstack(layers)[::2, ::2])
    return np.stack(rows)


def examples(images, region, rng, num):
    y, x = np.where(region)
    if not len(y) or min(region.shape) < 80:
        raise ValueError(
            "Need a nonempty region in images at least 80 pixels wide and tall"
        )
    patches = []
    for j, i in rng.integers([0, 0], [len(images), len(y)], (num, 2)):
        v, u = np.clip((y[i] - 40, x[i] - 40), 0, np.array(region.shape) - 80)
        patch = images[j, v : v + 80, u : u + 80]
        edited, weight = split(patch, None, rng)
        coords = np.argwhere(
            (weight[::2, ::2] > 0.5) & region[v : v + 80 : 2, u : u + 80 : 2]
        )
        if not len(coords):
            continue
        indices = coords[rng.integers(len(coords), size=16)]
        # Score the same coordinates before and after the edit.
        features = encode([patch, edited])
        patches.append(features[:, indices[:, 0], indices[:, 1]])
    if not patches:
        raise ValueError("No edit intersected the candidate region")
    return np.stack(patches)


@torch.random.fork_rng(devices=[])
def fit(samples, seed, steps=400):
    torch.manual_seed(seed)
    x = (
        torch.from_numpy(np.concatenate(samples))
        .transpose(0, 1)
        .reshape(2, -1, samples[0].shape[-1])
    )
    net = nn.Sequential(
        nn.Linear(x.shape[-1], 48),
        nn.SiLU(),
        nn.Linear(48, 32),
        nn.SiLU(),
        nn.Linear(32, 1),
    )
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(steps):
        scores = net(x[:, torch.randint(x.shape[1], (512,))])
        loss = (
            nn.functional.softplus(scores[0]).mean()
            + nn.functional.softplus(-scores[1]).mean()
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return net.eval()


@torch.no_grad()
def accuracy(net, samples):
    scores = net(torch.from_numpy(samples)).squeeze(-1)
    return [
        int((scores[:, 0] <= 0).sum()),
        int((scores[:, 1] > 0).sum()),
        int(scores[:, 1].numel()),
    ]


def choose(train, regions, seed, *, control=False):
    if len(regions) < 2:
        return None, [], []
    held = train[::5]
    remain = train[np.arange(len(train)) % 5 != 0]
    samples = [examples(remain, r, np.random.default_rng(seed), 320) for r in regions]
    net = fit(samples, seed)
    validation = [
        examples(held, r, np.random.default_rng(seed + 1), 256) for r in regions
    ]
    counts = [accuracy(net, v) for v in validation]
    baseline = []
    if control:
        random = fit(samples, seed, steps=0)
        baseline = [accuracy(random, v) for v in validation]
    return best(counts), counts, baseline


def best(counts):
    values = [(clean + edited) / (2 * total) for clean, edited, total in counts]
    highest = max(values)
    if highest <= 0.5 or values.count(highest) > 1:
        return None
    return values.index(highest)


def candidates(train):
    _, regions = compartments(train)
    # Use the same ordering for deployment and the mirrored control.
    return sorted(regions, key=lambda m: float(np.where(m)[1].mean()))


def select(train, seed):
    regions = candidates(train)
    idx, _, _ = choose(train, regions, seed)
    return None if idx is None else regions[idx]


def collect(root):
    from .blemish import smoothest

    train = load_normals(root / "train/good")
    regions = candidates(train)
    previous = smoothest(train)
    result = {"candidates": len(regions)}
    if len(regions) < 2:
        if previous is not None:
            raise ValueError("Previous model selected a lone candidate")
        return result
    for name, images in (("normal", train), ("mirrored", train[:, :, ::-1])):
        parts = candidates(images)
        reference = previous if name == "normal" else previous[:, ::-1]
        runs = {}
        for seed in (42, 7):
            idx, counts, control = choose(images, parts, seed, control=True)
            selected = parts[idx] if idx is not None else np.zeros_like(reference)
            runs[str(seed)] = {
                "counts": counts,
                "untrained": control,
                "index": idx,
                "different_pixels": int(np.count_nonzero(selected != reference)),
            }
        result[name] = {
            "boxes": [list(cv.boundingRect(r.astype("uint8"))) for r in parts],
            "runs": runs,
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps({r.name: collect(r) for r in args.roots}))
