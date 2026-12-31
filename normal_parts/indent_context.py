"""Learn to distinguish ordinary high responses from simulated damage."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import item_indent as base


def regions(bank, fields):
    out = []
    for tile, field in zip(bank, fields, strict=True):
        _, (_, y, x) = base.items.dep.injury.strongest(field[None])
        out.append(cv.getRectSubPix(tile, (35, 35), (float(2 * x), float(2 * y))))
    return np.stack(out)


def describe(patches):
    y, x = np.indices((35, 35)) - 17
    distance = np.hypot(y, x)
    columns = []
    for lo, hi in ((0, 3), (3, 6), (6, 10), (10, 15)):
        pixels = patches[:, (distance >= lo) & (distance < hi)].astype("f")
        columns.extend((pixels.mean(1), pixels.std(1)))
    return torch.from_numpy(np.stack(columns, 1)).flatten(1)


def peaks(fields):
    return np.array([base.items.dep.injury.strongest(z[None])[0] for z in fields])


@torch.random.fork_rng(devices=[])
def fit(x, y, seed):
    torch.manual_seed(seed)
    mean = x.mean(0)
    scale = x.std(0).clamp_min(1)
    x = (x - mean) / scale
    target = torch.tensor(y, dtype=torch.float32)
    model = nn.Sequential(
        nn.Linear(x.shape[1], 32),
        nn.SiLU(),
        nn.Linear(32, 16),
        nn.SiLU(),
        nn.Linear(16, 1),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    for _ in range(250):
        ids = torch.randint(len(x), (128,))
        loss = nn.functional.mse_loss(
            model(x[ids] + torch.randn_like(x[ids]) * 0.05).flatten(), target[ids]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval(), mean, scale


@torch.no_grad()
def residual(models, x, y):
    expected = np.mean(
        [net((x - mu) / sd).flatten().numpy() for net, mu, sd in models], 0
    )
    return np.where(y > 0, y - expected, 0.0).clip(min=0)


def train(x, y):
    return [fit(x, y, s) for s in base.SEEDS]


def review(x, y, n, cut, folds=5):
    # Withhold entire source photographs from context regression.
    if n < 1 or len(y) % n or len(y) // n < folds or folds < 2:
        raise ValueError("Invalid photo grouping")
    ids = np.arange(len(y)) // n % folds
    held = np.zeros(len(y))
    for fold in range(folds):
        use = ids != fold
        if not (y[~use] > 0).any():
            continue
        models = train(x[use], y[use])
        held[~use] = residual(models, x[~use], y[~use])
    scores = held.reshape(-1, n).max(1)
    return [float(scores.max()), int((scores > cut).sum())]


def observations(nets, bank, n):
    fields = base.field(nets, bank, n)
    flat = fields.reshape(-1, *fields.shape[-2:])
    return fields, describe(regions(bank, flat)), peaks(flat)


def learn(root, audit=False):
    models = []
    train_images = base.load_normals(root / "train/good")
    for cell, params, nets, _ in base.learn(root):
        n = params[0]
        bank, _ = base.items.crops(train_images, cell, params)
        val, _ = base.items.crops(
            base.load_normals(root / "validation/good"), cell, params
        )
        _, x, y = observations(nets, bank, n)
        _, u, v = observations(nets, val, n)
        regressors = train(x, y)
        a = residual(regressors, x, y)
        b = residual(regressors, u, v)
        limit = float(max(a.max(), b.max()))
        held = review(x, y, n, limit)
        details = None
        if audit:
            details = {
                "train": float(a.max()),
                "validation": float(b.max()),
                "held": held,
                "sensitivity": [
                    review(x, y, n, limit, folds)[0] for folds in (3, 7, 10)
                ],
            }
        limit = max(limit, held[0])
        models.append((cell, params, nets, regressors, limit, details))
    return models


def inspect(fields, frames, scores, limit, shape):
    for row, fs, values in zip(fields, frames, scores, strict=True):
        j = values.argmax()
        mask = np.zeros(shape, bool)
        if values[j] > limit and np.isfinite(fs).all():
            _, (_, y, x) = base.items.dep.injury.strongest(row[j : j + 1])
            mask = base.items.dep.outline(row, (j, y, x), fs, shape)
        yield mask


def propose(images, models):
    out = np.zeros(images.shape[:3], bool)
    highest = np.zeros(len(images))
    for cell, params, nets, regressors, limit, _ in models:
        bank, frames = base.items.crops(images, cell, params)
        fields, x, y = observations(nets, bank, params[0])
        values = residual(regressors, x, y).reshape(len(images), -1)
        highest = np.maximum(highest, values.max(1))
        out |= np.stack(list(inspect(fields, frames, values, limit, images.shape[1:3])))
    return out, highest


def predict(image, prior, models):
    if prior.any() or not models:
        return prior
    return propose(image[None], models)[0][0]


def record(root):
    models = learn(root, audit=True)
    if not models:
        return None
    data = {}
    healthy = []
    strengths = {}
    paths = [
        p
        for group in base.GROUPS
        for p in sorted((root / "test" / group).glob("*.png"))
    ]
    for start in range(0, len(paths), 32):
        batch = paths[start : start + 32]
        images = np.stack([base.read(p) for p in batch])
        predictions, scores = propose(images, models)
        for path, mask, score in zip(batch, predictions, scores, strict=True):
            group = path.parent.name
            if group == "good":
                healthy.append(float(score))
            if mask.any():
                truth = (
                    np.zeros_like(mask)
                    if group == "good"
                    else base.load_mask(root, group, path, mask.shape)
                )
                key = group + "/" + path.stem
                data[key] = base.count(mask, truth)
                strengths[key] = float(score)
    return {
        "audit": [m[-1] for m in models],
        "healthy": max(healthy),
        "strengths": strengths,
        "proposals": [[m[-2] for m in models], data],
    }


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
