"""Account for transitions between nearby colors in learned region histograms."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .shared_dense_attention import attend, describe, distances, learn
from .shared_dense_balance import residual
from .shared_dense_identity import palette
from .shared_dense_prior import evaluate
from .shared_dense_regions import indices
from .shared_dense_slots import fit, load_collections, partition


def width(centers):
    return (
        torch.cdist(centers, centers)
        .fill_diagonal_(torch.inf)
        .amin(1)
        .median()
        .clamp_min(1e-5)
    )


def kernel(centers, band):
    if band == 0:
        return torch.eye(len(centers))
    return (-0.5 * (torch.cdist(centers, centers) / band).square()).softmax(1)


def changes(hist, query):
    weights = learn(hist)
    ref = attend(distances(hist, hist), weights, training=True)
    alpha = attend(distances(query, hist), weights)
    usual = residual(hist, ref, hist)
    change = residual(hist, alpha, query)
    scale = usual.square().mean(1, keepdim=True)
    return change, scale + 0.1 * scale.mean() + 1e-5


def render(bank, observed, areas, mix, z):
    field = torch.empty_like(observed, dtype=torch.float)
    for t, (i, j) in enumerate(areas):
        reference = torch.nn.functional.one_hot(bank[:, i, j], len(mix)).float().mean(0)
        extra = z[t].clamp_min(0) @ mix.T
        missing = (-z[t]).clamp_min(0) @ mix.T
        field[:, i, j] = torch.maximum(
            extra.gather(1, observed[:, i, j]), missing @ reference.T
        )
    return [cv.blur(v, (3, 3)) for v in field.numpy()]


def maps(bank, hist, observed, query, areas, mix):
    change, scale = changes(hist @ mix, query @ mix)
    return render(bank, observed, areas, mix, change / scale.sqrt())


def compare(labels, train, images, nvalid, seed):
    areas = indices(labels)
    centers = palette(train, seed)
    bank, hist = describe(train, centers, areas=areas)
    observed, query = describe(images, centers, areas=areas)
    scores = {}
    for name, factor in [("hard", 0), ("half", 0.5), ("median", 1), ("double", 2)]:
        scores[name] = maps(
            bank, hist, observed, query, areas, kernel(centers, width(centers) * factor)
        )
    return scores, None


def main(method):
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[1:]))
    collections = load_collections(roots)
    models = {seed: fit(collections, seed) for seed in (42, 7)}

    def report(train, images, nvalid, seed):
        return method(partition(models[seed], train), train, images, nvalid, seed)

    for root in roots:
        for line in evaluate(root, report):
            print(line, flush=True)


if __name__ == "__main__":
    main(compare)
