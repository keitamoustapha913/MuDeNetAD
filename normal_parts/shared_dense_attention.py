"""Learn which other parts predict a hidden region from healthy photos alone."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .shared_dense_identity import palette
from .shared_dense_prior import evaluate


def regions(h, w, side=4):
    return [
        (
            slice(i * h // side, (i + 1) * h // side),
            slice(j * w // side, (j + 1) * w // side),
        )
        for i in range(side)
        for j in range(side)
    ]


def describe(images, centers, side=4, areas=None):
    x = torch.from_numpy(np.stack(images))
    labels = torch.cat(
        [torch.cdist(t, centers).argmin(1) for t in x.reshape(-1, 3).split(8192)]
    ).reshape(x.shape[:-1])
    hist = []
    if areas is None:
        areas = regions(*labels.shape[1:], side)
    for i, j in areas:
        ids = labels[:, i, j].flatten(1)
        counts = torch.zeros(len(x), len(centers))
        counts.scatter_add_(1, ids, torch.ones_like(ids, dtype=torch.float))
        hist.append(counts / ids.shape[1])
    return labels, torch.stack(hist)


def distances(query, reference):
    return torch.cdist(query.sqrt(), reference.sqrt()).square()


def attend(diff, weights, training=False):
    # Rows correspond to hidden tiles. No tile can use its own similarity.
    energy = weights.abs().fill_diagonal_(0) @ diff.flatten(1)
    energy = energy.reshape_as(diff)
    if training:
        energy.diagonal(dim1=1, dim2=2).fill_(torch.inf)
    return (-energy).softmax(-1)


def learn(hist, steps=160):
    diff = distances(hist, hist)
    weights = torch.full((len(hist), len(hist)), 0.5, requires_grad=True)
    opt = torch.optim.Adam([weights], lr=0.12)
    for _ in range(steps):
        probs = attend(diff, weights, True)
        predicted = probs @ hist
        loss = -(hist * (predicted + 1e-5).log()).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return weights.detach().abs().fill_diagonal_(0)


def fields(train, images, nvalid, seed, side=4, areas=None):
    if areas is None:
        areas = regions(*train.shape[1:3], side)
    centers = palette(train, seed)
    ids, hist = describe(train, centers, side, areas)
    _, query = describe(images, centers, side, areas)
    diff = distances(query, hist)
    weights = learn(hist)
    learned = attend(diff, weights)
    equal = attend(
        diff,
        weights.mean(1, keepdim=True).expand_as(weights)
        * len(weights)
        / (len(weights) - 1),
    )
    total = torch.bincount(ids.reshape(-1), minlength=len(centers)).float() + 1
    base = total / total.sum()
    x = torch.from_numpy(np.stack(images))
    out = {}
    errors = {}
    for name, alpha in [("equal", equal), ("learned", learned)]:
        scores = torch.empty(x.shape[:-1])
        err = 0.0
        for t, (i, j) in enumerate(areas):
            onehot = torch.nn.functional.one_hot(ids[:, i, j], len(centers)).float()
            p = (alpha[t] @ onehot.flatten(1)).reshape(len(images), *onehot.shape[1:])
            p = (len(train) * p + base) / (len(train) + 1)
            err += float((p[:nvalid] @ centers - x[:nvalid, i, j]).square().sum())
            gap = (x[:, i, j, None, :] - centers).square().sum(-1)
            scores[:, i, j] = (
                (-(p.log() - gap / (2 * 0.08**2)).logsumexp(-1)).clamp_min(0).sqrt()
            )
        errors[name] = 127.5 * np.sqrt(err / x[:nvalid].numel())
        out[name] = [cv.blur(v, (3, 3)) for v in scores.numpy()]
    return out, errors


def compare_sizes(train, images, nvalid, seed):
    scores, errors = {}, {}
    for side in (2, 4, 8):
        result, rmse = fields(train, images, nvalid, seed, side)
        for method, values in result.items():
            name = f"{side}_{method}"
            scores[name] = values
            errors[name] = rmse[method]
    return scores, errors


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        for line in evaluate(root, compare_sizes):
            print(line, flush=True)
