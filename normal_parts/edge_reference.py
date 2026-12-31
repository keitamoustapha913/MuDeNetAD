"""Estimate alarm limits from healthy feature distances across two reference sets."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import edge_embedding as embedding
from . import shared_edges
from .data import read
from .surface_coherence import describe

SEEDS = ("42", "7")
METHODS = ("validation", "outer_fence", "broad", "both", "broad_fence")


def split(root):
    train = sorted((root / "train/good").glob("*.png"))
    return train[::5], {
        "fit": [p for i, p in enumerate(train) if i % 5],
        "validation": sorted((root / "validation/good").glob("*.png")),
    }


def matrix(rows, seed):
    if not rows or any(set(row) != set(SEEDS) for row in rows.values()):
        raise ValueError("Missing reference scores")
    x = np.asarray([row[seed] for row in rows.values()], dtype=float)
    if x.shape != (len(rows), 2) or not np.isfinite(x).all() or x.min() <= 0:
        raise ValueError("Invalid reference peak")
    return x


def thresholds(profile, seed):
    validation = matrix(profile["validation"], seed)
    fit = matrix(profile["fit"], seed)
    held = validation.max(0)
    joint = np.maximum(held, fit.max(0))
    q1, q3 = np.percentile(validation[:, 1], [25, 75])
    fence = q3 + 3 * (q3 - q1)
    return {
        "validation": held,
        "outer_fence": np.array([held[0], max(held[1], fence)]),
        "broad": np.array([held[0], joint[1]]),
        "both": joint,
        "broad_fence": np.array([held[0], max(joint[1], fence)]),
    }


@torch.no_grad()
def responses(image, models, params):
    features = torch.from_numpy(describe(image, True))
    return {
        s: embedding.distance(net[:-1]((features - mu) / sd), params[s])
        for s, (net, mu, sd) in models.items()
    }


def reference(root, models):
    local, files = split(root)
    params = {
        s: embedding.fit_local(embedding.embed(read(p), model) for p in local)
        for s, model in models.items()
    }
    profile = {}
    for group, paths in files.items():
        profile[group] = {}
        for path in paths:
            raw = responses(read(path), models, params)
            profile[group][path.stem] = {
                s: [float(x.max()) for x in embedding.fields(v)] for s, v in raw.items()
            }
    return params, profile


def accept(peaks, limits):
    return all(np.all(np.asarray(peaks[s]) > limits[s]) for s in SEEDS)


def inspector(models, params, profile, seed, method):
    if str(seed) not in SEEDS:
        raise ValueError("Unknown outline seed")
    limits = {s: thresholds(profile, s)[method] for s in SEEDS}

    def predict(image, previous):
        if previous.any():
            return previous
        raw = responses(image, models, params)
        options = {
            s: embedding.candidate(raw[s], limits[s], image.shape[:2]) for s in SEEDS
        }
        if any(value is None for value in options.values()) or not accept(
            {s: options[s][0] for s in SEEDS}, limits
        ):
            return previous
        return options[str(seed)][1][1]

    return predict


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    roots = parser.parse_args().roots
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    _, models = shared_edges.fit(roots)
    print(
        json.dumps(
            {r.name: reference(r, models)[1] for r in roots},
            separators=(",", ":"),
            allow_nan=False,
        )
    )
