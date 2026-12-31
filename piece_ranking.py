"""Diagnostic upper bounds on region selection with a different threshold per photo."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from dense_compatibility import cells
from localization_metrics import load_mask
from moving_groups import Appearance
from normal_parts.data import read
from piece_graph import Compatibility, describe


def best_prefix(area, hits, scores):
    """Include all tied scores together. No threshold is exported."""
    if len(area) != len(scores) or hits.sum() <= 0 or not np.isfinite(scores).all():
        raise ValueError("Invalid ranking")
    order = np.argsort(-scores)
    end = np.r_[np.diff(scores[order]) != 0, True]
    dice = 200 * hits[order].cumsum() / (hits.sum() + area[order].cumsum())
    return float(dice[end].max())


def diagnostic(ids, truth, scores):
    labels = cv.resize(ids, truth.shape[::-1], interpolation=cv.INTER_NEAREST)
    area = np.bincount(labels.ravel())
    hits = np.bincount(labels[truth], minlength=len(area))
    return {
        name: best_prefix(area, hits, s)
        for name, s in (scores | {"oracle": hits / area}).items()
    }


def check(root, seed=42):
    train = np.stack(
        [cells(read(p)) for p in sorted((root / "train/good").glob("*.png"))]
    )
    encoder = Appearance.fit(train, seed)
    labels = encoder.assign(train).argmax(-1)
    rows = [describe(x, y)[1] for x, y in zip(train, labels, strict=True)]
    models = {
        f"{a}_{b}": Compatibility.fit(
            rows, seed, b == "neighbors", same_type=a == "matched"
        )
        for a in ("any", "matched")
        for b in ("geometry", "neighbors")
    }
    mean = train.mean(0)
    scale = train.std(0).clip(0.01)
    out = {}
    for group in ("logical_anomalies", "structural_anomalies"):
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            data = cells(image)
            ids, pieces = describe(data, encoder.assign(data).argmax(-1))
            scores = {name: model.score(pieces) for name, model in models.items()}
            residual = (((data - mean) / scale) ** 2).mean(-1)
            scores["residual"] = np.bincount(
                ids.ravel(), weights=residual.ravel()
            ) / np.bincount(ids.ravel())
            truth = load_mask(root, group, path, image.shape[:2])
            out[group + "/" + path.stem] = diagnostic(ids, truth, scores)
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    for root in map(Path, sys.argv[1:]):
        print(json.dumps([root.name, check(root)], allow_nan=False), flush=True)
