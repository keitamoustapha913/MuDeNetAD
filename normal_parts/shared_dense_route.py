"""Compare learned object occupancy against regional color coverage."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .shared_dense_attention import describe
from .shared_dense_identity import palette
from .shared_dense_light import offsets
from .shared_dense_objects import detect, fit
from .shared_dense_prior import evaluate
from .shared_dense_regions import indices
from .shared_dense_slots import fit as group
from .shared_dense_slots import load_collections, partition
from .shared_dense_tones import kernel, maps, width
from .shared_dense_transfer import outline


def background(labels, train, images, nvalid, seed):
    areas = indices(labels)
    x = np.concatenate((train, np.stack(images)))
    x = np.clip(x - offsets(train, x).mean(-1, keepdims=True), -1, 1)
    centers = palette(x[: len(train)], seed)
    bank, hist = describe(x[: len(train)], centers, areas=areas)
    observed, query = describe(x[len(train) :], centers, areas=areas)
    scores = maps(
        bank, hist, observed, query, areas, kernel(centers, width(centers) / 2)
    )
    half = max(float(v.max()) for v in scores[:nvalid]) / 2
    return np.stack([outline(v - half, half, v.shape) for v in scores])


def compare(labels, train, images, nvalid, seed, shared, details):
    base = background(labels, train, images, nvalid, seed)
    scores = {"coverage": base}
    for name, model in [
        ("chroma", None),
        ("random", fit(train, seed, 0)),
        ("local", fit(train, seed)),
        ("shared", shared),
    ]:
        p, pred, similar = detect(train, images, nvalid, model)
        details.append((name, p, similar))
        scores[name] = base if pred is None else pred
        if name == "shared":
            scores["union"] = base if pred is None else (base | pred)
            scores["select"] = pred if similar else base
    return {k: v.astype("f") for k, v in scores.items()}, None


def fit_shared(collections, seed):
    return fit(np.concatenate([t.reshape(-1, 3) for t in collections]), seed)


def report(roots):
    collections = load_collections(roots)
    models = {s: (group(collections, s), fit_shared(collections, s)) for s in (42, 7)}
    for root in roots:
        details = []

        def predictor(train, images, nvalid, seed, root=root, details=details):
            model, shared = models[seed]
            rows = []
            result = compare(
                partition(model, train), train, images, nvalid, seed, shared, rows
            )
            for name, p, similar in rows:
                status = (
                    "inactive"
                    if p is None
                    else f"objects {p.count} train {p.matches} validation {p.valid} similar {int(similar)}"
                )
                details.append(f"{root.name} {seed} {name} {status}")
            return result

        for line in evaluate(root, predictor):
            parts = line.split()
            yield " ".join(parts[:4] + parts[6:])
        yield from details


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for line in report(list(map(Path, sys.argv[1:]))):
        print(line, flush=True)
