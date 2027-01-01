"""Estimate when trimming would improve an imperfect component outline."""

import numpy as np
import torch
from torch import nn

from boundary_affinity import band, proposals, simulate
from normal_parts.data import read


def describe(image, prior, edited):
    removed = prior & ~edited
    if not removed.any() or not edited.any() or (edited & ~prior).any():
        raise ValueError("Expected a nonempty strict subset")
    edge = band(prior)
    n = prior.sum()
    outer = edge & ~prior
    color = image.astype("f") / 255
    kept = color[edited]
    lost = color[removed]
    adjacent = color[outer]
    if not len(adjacent):
        raise ValueError("Missing context")
    return [
        float((edge & prior).sum() / n),
        float(removed.sum() / n),
        float(kept.std(0).mean()),
        float(adjacent.std(0).mean()),
        float(lost.std(0).mean()),
        *[
            float(np.linalg.norm(a.mean(0) - b.mean(0)))
            for a, b in [(kept, adjacent), (lost, kept), (lost, adjacent)]
        ],
    ]


def gain(prior, edited, truth):
    def dice(mask):
        return 2 * (mask & truth).sum() / (mask.sum() + truth.sum())

    return float(dice(edited) - dice(prior))


def trials(roots, net, seed):
    rng = np.random.default_rng(seed + 100)
    for root in roots:
        paths = sorted((root / "validation/good").glob("*.png"))
        for i in rng.permutation(len(paths))[:32]:
            im = read(paths[i])
            for _ in range(24):
                y, x = [rng.integers(s - 63) for s in im.shape[:2]]
                image, prior, truth = simulate(im[y : y + 64, x : x + 64], rng)
                edited = proposals(net, image, prior, methods=("trim95",))["trim95"]
                if not np.array_equal(prior, edited):
                    yield describe(image, prior, edited), gain(prior, edited, truth)


@torch.random.fork_rng(devices=[])
def fit(rows, seed, steps=400):
    torch.manual_seed(seed)
    features, delta = zip(*rows, strict=True)
    x = torch.tensor(features, dtype=torch.float32)
    y = torch.tensor(delta, dtype=torch.float32)
    if not (y < 0).any() or not (y > 0).any():
        raise ValueError("Need positive and negative outcomes")
    center = x.mean(0)
    scale = x.std(0).clamp_min(0.001)
    z = (x - center) / scale
    model = nn.Sequential(nn.Linear(z.shape[1], 16), nn.SiLU(), nn.Linear(16, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
    for _ in range(steps):
        logits = model(z)[:, 0]
        loss = nn.functional.binary_cross_entropy_with_logits(
            logits, (y > 0).float(), weight=y.abs() / y.abs().mean()
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval(), center, scale


@torch.no_grad()
def decide(model, features):
    net, center, scale = model
    x = torch.tensor(features, dtype=torch.float32)
    return float(net((x - center) / scale).sigmoid().item())


def review(net, model, image, prior):
    edited = proposals(net, image, prior, methods=("trim95",))["trim95"]
    result = {"trim95": edited, "utility": prior, "cautious": prior}
    if not np.array_equal(prior, edited):
        score = decide(model, describe(image, prior, edited))
        for key, level in (("utility", 0.5), ("cautious", 0.9)):
            if score > level:
                result[key] = edited
    return result
