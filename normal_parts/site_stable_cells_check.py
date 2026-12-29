"""Measure cell edits and missing dividers on collections with stable partitions."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import site_stable_cells as cells
from .data import read
from .site_mass_geometry_check import summarize

METHODS = ("rule", "network", "edges", "statistical", "combined")


def photos(paths):
    return np.stack(
        [cv.resize(read(p), (96, 96), interpolation=cv.INTER_AREA) for p in paths]
    )


def predictions(model, train, val, test, seed):
    low = min(cells.edge_strength(g, model.cells).min() for g in (train, val))
    edges = cells.missing_edges(test, model.cells, low)
    network = model.predict(test)
    net = cells.fit_edges(train, model.cells, seed)
    learned = cells.learned_edges(net, model.cells, val, test)
    return {
        "rule": model.predict(test, rule=True),
        "network": network,
        "edges": learned,
        "statistical": network | edges,
        "combined": network | learned,
    }


def records(masks, truth, healthy):
    rows = []
    for mask, gt, good in zip(masks, truth, healthy, strict=True):
        pred = (
            cv.resize(mask.astype("B"), gt.shape[::-1], interpolation=cv.INTER_NEAREST)
            > 0
        )
        rows.append((good, not good, pred.sum(), gt.sum(), (pred & gt).sum()))
    return rows


def extend(root, previous):
    result = {
        seed: dict.fromkeys(METHODS, rows["symmetric"])
        for seed, rows in previous.items()
    }
    todo = [s for s in (42, 7) if s not in result]
    if not todo:
        return result
    train = photos(sorted(root.glob("train/good/*.png")))
    val = photos(sorted(root.glob("validation/good/*.png")))
    test = None
    for seed in todo:
        model = cells.StableCells.learn(train, val, seed)
        if model is None:
            print(root.name, seed, "no stable cells", flush=True)
            continue
        if test is None:
            paths = sorted(root.glob("test/good/*.png")) + sorted(
                root.glob("test/logical_anomalies/*.png")
            )
            test = photos(paths)
            shape = read(paths[0]).shape[:2]
            healthy = [p.parent.name == "good" for p in paths]
            truth = [
                np.zeros(shape, bool)
                if good
                else load_mask(root, p.parent.name, p, shape)
                for p, good in zip(paths, healthy, strict=True)
            ]
        result[seed] = {
            name: records(mask, truth, healthy)
            for name, mask in predictions(model, train, val, test, seed).items()
        }
        for name, rows in result[seed].items():
            print(root.name, seed, len(model.cells), name, summarize(rows), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in parser.parse_args().roots:
        extend(root, {})
