"""Learn which candidate outline fits an inserted foreign texture."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import material_patch as patch
from .outline_utility import dice


def edit(image, parts, mode, rng):
    region = parts[rng.integers(len(parts))][0]
    h, w = image.shape[:2]
    y, x = (np.argwhere(region)[rng.integers(region.sum())] + 0.5) * [
        h / region.shape[0],
        w / region.shape[1],
    ]
    radius = int(rng.uniform(0.035, 0.18) * min(h, w))
    axes = radius, int(radius * rng.uniform(0.35, 1))
    target = np.zeros((h, w), "B")
    cv.ellipse(target, (int(x), int(y)), axes, rng.uniform(0, 180), 0, 360, 1, -1)
    if mode == 0:
        fill = np.roll(image, rng.integers([h, w]), axis=(0, 1))
    elif mode == 1:
        fill = rng.uniform(0, 255, 3)
    elif mode == 2:
        fill = image.astype("f") * rng.uniform(0.2, 0.8)
    else:
        fill = cv.blur(image, (21, 21)).astype("f") * rng.uniform(0.5, 1.3)
    alpha = cv.GaussianBlur(target.astype("f"), (5, 5), 1)[:, :, None]
    return np.clip(image * (1 - alpha) + fill * alpha, 0, 255).astype(
        "B"
    ), target.astype(bool)


def describe(image, masks):
    rough, grown = masks[:2]
    values = [np.log(grown.sum() / rough.sum()), (rough & grown).sum() / rough.sum()]
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")
    contrast = abs(gray - cv.blur(gray, (9, 9)))
    for m in (rough, grown):
        edge = m & ~cv.erode(m.astype("B"), np.ones((3, 3), "B")).astype(bool)
        area = m.sum()
        values.extend(
            [
                np.log(area / m.size),
                edge.sum() / np.sqrt(area),
                gray[m].std(),
                contrast[m].mean(),
                contrast[edge].mean() if edge.any() else 0,
            ]
        )
    return np.array(values, "f")


def examples(images, parts, seed, repeats):
    rng = np.random.default_rng(seed)
    rows = []
    for i, im in enumerate(images):
        for k in range(repeats):
            mode = (i + k) % 4
            image, truth = edit(im, parts, mode, rng)
            result = patch.proposals(image, parts)
            if result is None:
                rows.append((i, mode, None, [0.0, 0.0, 0.0]))
            else:
                masks = result[1]
                rows.append(
                    (i, mode, describe(image, masks), [dice(m, truth) for m in masks])
                )
    return rows


@torch.random.fork_rng(devices=[])
def fit(rows, seed):
    torch.manual_seed(seed)
    pairs = [(x, (d[1] - d[0]) / 100) for _, _, x, d in rows if x is not None]
    x = torch.tensor(np.stack([v for v, _ in pairs]))
    y = torch.tensor([v for _, v in pairs], dtype=torch.float32)
    mu = x.mean(0)
    sd = x.std(0, unbiased=False).clamp_min(0.001)
    net = nn.Sequential(nn.Linear(x.shape[1], 24), nn.SiLU(), nn.Linear(24, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(150):
        loss = (net((x - mu) / sd).flatten() - y).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval(), mu, sd


@torch.no_grad()
def gain(model, x):
    net, mu, sd = model
    return float(net((torch.from_numpy(x) - mu) / sd).item())


def validation(rows, models):
    scores = []
    for i, mode, x, d in rows:
        choices = [int(x is not None and gain(model, x) > 0) for model in models]
        scores.append([i, mode, *d, *[d[j] for j in choices]])
    data = np.array(scores)
    means = data[:, 2:].mean(0)
    by_photo = np.stack(
        [data[data[:, 0] == i, 2:].mean(0) for i in np.unique(data[:, 0])]
    )
    changes = by_photo[:, 3:] - by_photo[:, 2:3]
    rng = np.random.default_rng(42)
    boot = changes[rng.integers(len(changes), size=(5000, len(changes)))].mean(1)
    return {
        "trials": len(rows),
        "proposals": sum(x is not None for _, _, x, _ in rows),
        "means": means.tolist(),
        "modes": [data[data[:, 1] == m, 2:].mean(0).tolist() for m in range(4)],
        "difference_interval": np.percentile(boot, [2.5, 97.5], axis=0).T.tolist(),
        "per_photo": by_photo.tolist(),
    }


def training(root, parts, partial_seed=42):
    paths = sorted((root / "train/good").glob("*.png"))
    images = [patch.read(p) for p in paths]
    return examples(images, parts, 42, 2), partial_examples(images, parts, partial_seed)


def inspector(root, seed):
    parts = patch.learn(root)
    model = None
    if parts:
        ordinary, partial = training(root, parts)
        model = fit(ordinary + partial, seed)

    return predictor(parts, model)


def fit_images(train, valid, seeds):
    """Share discovered materials and synthetic outline pairs across seeds."""
    parts = patch.learn_images(train, valid)
    if not parts:
        return None
    rows = examples(train, parts, 42, 2) + partial_examples(train, parts, 42)
    return {seed: predictor(parts, fit(rows, seed)) for seed in seeds}


def predictor(parts, model):
    def predict(image, previous):
        if previous.any() or model is None:
            return previous
        result = patch.proposals(image, parts, guarded=False)
        if result is None:
            return previous
        masks = result[1]
        return masks[int(gain(model, describe(image, masks)) > 0)]

    return predict


def partial_examples(images, parts, seed):
    """Simulate a strong response limited to a small interior of an insertion."""
    rng = np.random.default_rng(seed)
    rows = []
    for i, im in enumerate(images):
        mode = i % 4
        image, truth = edit(im, parts, mode, rng)
        dist = cv.distanceTransform(truth.astype("B"), cv.DIST_L2, 5)
        y, x = np.unravel_index(dist.argmax(), dist.shape)
        shape = parts[0][0].shape
        center = (np.array([y, x]) * shape / truth.shape).astype(int)
        yy, xx = np.indices(shape)
        radius = rng.uniform(0.15, 0.55) * dist.max() * shape[0] / truth.shape[0]
        field = np.float32((yy - center[0]) ** 2 + (xx - center[1]) ** 2 <= radius**2)
        region = max((p[0] for p in parts), key=lambda m: float(m[tuple(center)]))
        masks = patch.outlines(image, field, region)
        rows.append((i, mode, describe(image, masks), [dice(m, truth) for m in masks]))
    return rows


def record(root, edit_seed=7, partial_seed=42):
    parts = patch.learn(root)
    if not parts:
        return None
    ordinary, partial = training(root, parts, partial_seed)
    models = [
        fit(data, s) for data in (ordinary, ordinary + partial) for s in patch.SEEDS
    ]
    val = [patch.read(p) for p in sorted((root / "validation/good").glob("*.png"))]
    rows = examples(val, parts, edit_seed, 4)
    check = validation(rows, models)
    test = {}
    for group in patch.GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            image = patch.read(path)
            result = patch.proposals(image, parts)
            if result is None:
                continue
            excess, masks = result
            descriptor = describe(image, masks)
            gains = [gain(net, descriptor) for net in models]
            truth = (
                np.zeros(image.shape[:2], bool)
                if group == "good"
                else patch.load_mask(root, group, path, image.shape[:2])
            )
            test[group + "/" + path.stem] = [
                gains,
                [excess, *[patch.count(m, truth) for m in masks]],
            ]
    return {"train": [len(ordinary), len(partial)], "validation": check, "test": test}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--edit-seed", type=int, default=7)
    parser.add_argument("--partial-seed", type=int, default=42)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: record(r, args.edit_seed, args.partial_seed) for r in args.roots},
            separators=(",", ":"),
            allow_nan=False,
        )
    )
