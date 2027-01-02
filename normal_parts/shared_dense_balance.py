"""Find changes in the amount of each color inside a group of healthy patches."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .shared_dense_attention import attend, describe, distances, learn, regions
from .shared_dense_identity import palette
from .shared_dense_prior import evaluate
from .shared_dense_regions import indices
from .shared_dense_slots import fit, load_collections, partition


def residual(hist, alpha, observed):
    expected = alpha @ hist
    delta = observed.sqrt() - expected.sqrt()
    return delta


def project(delta, ids, reference):
    extra = delta.clamp_min(0).gather(1, ids)
    missing = (-delta).clamp_min(0) @ reference.T
    return torch.maximum(extra, missing)


def amounts(train, images, seed, areas):
    centers = palette(train, seed)
    bank, hist = describe(train, centers, areas=areas)
    observed, query = describe(images, centers, areas=areas)
    weights = learn(hist)
    results = {}
    for mode, weight in [
        ("plain", torch.zeros_like(weights)),
        ("conditional", weights),
    ]:
        ref = attend(distances(hist, hist), weight, training=True)
        alpha = attend(distances(query, hist), weight)
        usual = residual(hist, ref, hist)
        change = residual(hist, alpha, query)
        scale = usual.square().mean(1, keepdim=True)
        z = change / (scale + 0.1 * scale.mean() + 1e-5).sqrt()
        field = torch.empty_like(observed, dtype=torch.float)
        for t, (i, j) in enumerate(areas):
            reference = (
                torch.nn.functional.one_hot(bank[:, i, j].flatten(1), len(centers))
                .float()
                .mean(0)
            )
            value = project(z[t], observed[:, i, j].flatten(1), reference)
            field[:, i, j] = value.reshape_as(field[:, i, j])
        results[mode] = [cv.blur(v, (3, 3)) for v in field.numpy()]
    return results


def compare(models, train, images, nvalid, seed):
    scores = {}
    for name, areas in [
        ("grid", regions(*train.shape[1:3])),
        ("slots", indices(partition(models[seed], train))),
    ]:
        for mode, values in amounts(train, images, seed, areas).items():
            scores[f"{name}_{mode}"] = values
    return scores, None


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    extra = int(sys.argv[1])
    roots = list(map(Path, sys.argv[2:]))
    collections = load_collections(roots)
    models = {seed: fit(collections, seed) for seed in (42, 7)}
    for root in roots:
        for line in evaluate(root, lambda *args: compare(models, *args), extra=extra):
            print(line, flush=True)
