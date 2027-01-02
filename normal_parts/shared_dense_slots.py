"""Learn one patch grouping network from masked reconstruction on healthy collections."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .data import read
from .shared_dense_attention import fields
from .shared_dense_identity import grid
from .shared_dense_prior import evaluate
from .shared_dense_regions import features, indices


def inputs(train):
    x = torch.from_numpy(features(train, "appearance").reshape(-1, 8))
    return (x - x.mean(0)) / x.std(0, unbiased=False).clamp_min(0.1)


def membership(logits):
    # Balance the slots so that common backgrounds cannot absorb the entire image.
    p = logits.clamp(-12, 12).exp()
    for _ in range(6):
        p = p / p.sum(0, keepdim=True)
        p = p / p.sum(1, keepdim=True)
    return p


def reconstruct(p, target, visible):
    a = p * visible[:, None]
    return p @ ((a.T @ target) / a.sum(0)[:, None].clamp_min(1e-6))


def fit(collections, seed, count=16, steps=800):
    dataset = []
    for train in collections:
        split = len(train) // 2
        if split == 0:
            raise ValueError("Need disjoint feature and reconstruction photos")
        target = train[split:]
        dataset.append(
            (
                inputs(train[:split]),
                torch.from_numpy(target.reshape(len(target), -1, 3)),
            )
        )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Linear(8, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, count),
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.004)
        for t in range(steps):
            x, colors = dataset[t % len(dataset)]
            sites = torch.randperm(len(x))[:1024]
            photos = torch.randperm(len(colors))[:8]
            u = x[sites]
            values = colors[photos][:, sites].transpose(0, 1).flatten(1)
            visible = torch.rand(len(u)) < 0.5
            p = membership(model(u))
            target = torch.cat((values, u[:, :2] * 0.65), 1)
            out = reconstruct(p, target, visible)
            loss = (out[~visible] - target[~visible]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def partition(model, train):
    return membership(model(inputs(train))).argmax(1).numpy().reshape(train.shape[1:3])


def networks(collections, index, seed, shared=None):
    return {
        "shared": fit(collections, seed) if shared is None else shared,
        "excluded": fit([x for i, x in enumerate(collections) if i != index], seed),
    }


def compare(models, train, images, nvalid, seed):
    scores, errors = {}, {}
    for name, model in models.items():
        areas = indices(partition(model, train))
        result, rmse = fields(train, images, nvalid, seed, areas=areas)
        for mode, values in result.items():
            key = f"{name}_{mode}"
            scores[key] = values
            errors[key] = rmse[mode]
    return scores, errors


def load_collections(roots):
    if len(roots) < 2 or len({r.resolve() for r in roots}) != len(roots):
        raise ValueError("Expected distinct product collections")
    return [
        np.stack([grid(read(p)) for p in sorted(root.glob("train/good/*.png"))[:96]])
        for root in roots
    ]


def run(roots):
    collections = load_collections(roots)
    shared = {seed: fit(collections, seed) for seed in (42, 7)}
    for index, root in enumerate(roots):

        def predictor(train, images, nvalid, seed, index=index):
            return compare(
                networks(collections, index, seed, shared[seed]),
                train,
                images,
                nvalid,
                seed,
            )

        yield from evaluate(root, predictor)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for line in run(list(map(Path, sys.argv[1:]))):
        print(line, flush=True)
