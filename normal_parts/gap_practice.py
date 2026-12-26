"""Learn which parts of an apparent gap are typical registration errors."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .data import load_normals
from .gap_support import supported
from .local_depth import LocalDepth, depth
from .outline_distance import OutlineDistance, gray
from .patch_balance_results import read
from .warning_cache import score, verified_masks


def descriptors(field, spread, mask):
    features = [field[mask], spread[mask]]
    present = np.float32(field > 0)
    for width in (5, 15, 31):
        for plane in (present, field, spread):
            features.append(cv.blur(plane, (width, width))[mask])
    return np.column_stack(features)


def practice(model, image, rng):
    plane = gray(image)
    outline = model.outline
    dist = outline.estimate(image)
    boundary = np.argwhere(abs(dist) < 0.5)
    if not len(boundary):
        return None
    y, x = boundary[rng.integers(len(boundary))]
    size = rng.uniform(0.02, 0.1) * min(plane.shape)
    shape = np.zeros_like(plane)
    axes = (max(1, round(size)), max(1, round(size * rng.uniform(0.25, 1))))
    cv.ellipse(shape, (int(x), int(y)), axes, rng.uniform(0, 180), 0, 360, 1, -1)
    target = (shape > 0) & (plane > outline.threshold)
    edited = image.copy()
    edited[shape > 0] = 0
    field = depth(outline, edited)
    select = (field > 0) & (abs(dist) < 10)
    if not (select & target).any() or not (select & ~target).any():
        return None
    sample = np.zeros_like(select)
    for label in (target, ~target):
        ids = np.flatnonzero(select & label)
        sample.flat[rng.choice(ids, min(len(ids), 256), replace=False)] = True
    return descriptors(field, model.spread, sample), target[sample]


def dataset(model, images, seed):
    rng = np.random.default_rng(seed)
    pairs = [p for im in images if (p := practice(model, im, rng)) is not None]
    if not pairs:
        raise ValueError("No simulated boundary examples")
    return tuple(np.concatenate(group) for group in zip(*pairs, strict=True))


@torch.no_grad()
def predict(net, features):
    return net(torch.from_numpy(features)).flatten().numpy()


def fit(train, val, seed):
    model = LocalDepth.learn(OutlineDistance.learn(train, val), train, val)
    features, labels = dataset(model, train, seed)
    x, y = torch.from_numpy(features), torch.from_numpy(labels).float()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(x.size(1), 24),
            nn.SiLU(),
            nn.Linear(24, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.005)
        for _ in range(800):
            idx = torch.randint(len(x), (1024,))
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(x[idx]).flatten(), y[idx]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    held, truth = dataset(model, val, seed + 1)
    logits = predict(net, held)
    thresholds = {
        "balanced": 0.0,
        "retain95": float(np.quantile(logits[truth], 0.05)),
        "retain99": float(np.quantile(logits[truth], 0.01)),
    }
    diagnostics = {
        k: [
            int((logits[truth] > v).sum()),
            int(truth.sum()),
            int((logits[~truth] > v).sum()),
            int((~truth).sum()),
        ]
        for k, v in thresholds.items()
    }
    return model, net, thresholds, diagnostics


def masks(fitted, image, old):
    model, net, thresholds, _ = fitted
    gaps = model.masks(image)
    if not gaps["joint"].any() or (old & gaps["grow9"]).sum() < old.sum() / 2:
        return {}
    part = old & gaps["joint"]
    if not part.any():
        return {}
    logits = predict(net, descriptors(depth(model.outline, image), model.spread, part))
    out = {}
    for name, value in thresholds.items():
        seeds = np.zeros_like(part)
        seeds[part] = logits > value
        for width, trimmed in supported(old, seeds, (4, 8, 12, 16)).items():
            out[f"{name}_{width}"] = trimmed
    return out


def run(root, cache, seed):
    train, val = (load_normals(root / g / "good") for g in ("train", "validation"))
    fitted = fit(train, val, seed)
    records = read(Path("normal_parts_trim_live.json.xz"))
    rows = {}
    for key, image, old, truth in verified_masks(
        root, cache, str(seed), records[str(seed)]
    ):
        if old.any():
            candidates = masks(fitted, image, old)
            if candidates:
                rows[key] = {
                    name: score(part, truth) for name, part in candidates.items()
                }
    return {"changes": rows, "limits": fitted[2], "control": fitted[3]}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    data = run(Path(sys.argv[2]), Path(sys.argv[3]), seed)
    with lzma.open(Path(sys.argv[4]) / f"{seed}.json.xz", "xt") as f:
        json.dump(data, f, allow_nan=False)
