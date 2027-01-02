"""Measure how far a patch lies from actual healthy examples near its position."""

import cv2 as cv
import numpy as np
import torch

from .data import read
from .shared_dense_covariance import codes
from .shared_dense_scale import main, test_examples
from .shared_dense_transfer import metrics


def pool(x):
    return cv.blur(x, (3, 3))[::2, ::2]


def nearest(train, query, exclude_self=False):
    """Match every query to the same site and to its eight neighbors, without wrapping."""
    fixed = local = None
    h, w = train.shape[:2]
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            dest = (
                slice(max(0, -dy), min(h, h - dy)),
                slice(max(0, -dx), min(w, w - dx)),
            )
            src = (slice(max(0, dy), min(h, h + dy)), slice(max(0, dx), min(w, w + dx)))
            x, y = query[dest], train[src]
            dist = torch.matmul(x, y.transpose(-1, -2))
            dist.mul_(-2).add_(x.square().sum(-1, keepdim=True)).add_(
                y.square().sum(-1).unsqueeze(-2)
            )
            if exclude_self:
                dist.diagonal(dim1=-2, dim2=-1).fill_(torch.inf)
            best = dist.amin(-1)
            if local is None:
                local = torch.full(query.shape[:-1], torch.inf)
            local[dest] = torch.minimum(local[dest], best)
            if dx == dy == 0:
                fixed = best
    return fixed.clamp_min_(0).sqrt_(), local.clamp_min_(0).sqrt_()


def search(features, n):
    x = torch.from_numpy(np.stack(features)).permute(1, 2, 0, 3).contiguous()
    train = x[:, :, :n].contiguous()
    _, usual = nearest(train, train, True)
    var = usual.square().mean(-1, keepdim=True)
    scale = (var + 0.1 * var.mean() + 1e-6).sqrt()
    for batch in x[:, :, n:].split(48, dim=2):
        fixed, local = nearest(train, batch)
        for group in zip(
            *(v.permute(2, 0, 1).numpy() for v in (fixed, local, local / scale)),
            strict=True,
        ):
            yield tuple(cv.blur(v, (3, 3)) for v in group)


def evaluate(root, net, seed, train):
    valid = [read(p) for p in sorted(root.glob("validation/good/*.png"))]
    test, truth = test_examples(root)
    features = [tuple(pool(x) for x in codes(net, im)) for im in train + valid + test]
    for name, group in zip(
        ("color", "neural"), zip(*features, strict=True), strict=True
    ):
        yield from report(root.name, seed, name, group, len(train), len(valid), truth)


def report(product, seed, name, features, n, validation_size, truth):
    results = search(features, n)
    for mode, values in zip(
        ("fixed", "near", "scaled"), zip(*results, strict=True), strict=True
    ):
        cutoff = max(float(v.max()) for v in values[:validation_size])
        fields = [v - cutoff / 2 for v in values[validation_size:]]
        yield f"{product} {seed} {name} {mode} {metrics(fields, truth, cutoff / 2)}"


if __name__ == "__main__":
    main(evaluate)
