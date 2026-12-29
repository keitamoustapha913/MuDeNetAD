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


def records(masks, truth, paths):
    rows = []
    for mask, gt, path in zip(masks, truth, paths, strict=True):
        group = path.parent.name
        pred = (
            cv.resize(mask.astype("B"), gt.shape[::-1], interpolation=cv.INTER_NEAREST)
            > 0
        )
        rows.append(
            (
                group == "good",
                group == "logical_anomalies",
                pred.sum(),
                gt.sum(),
                (pred & gt).sum(),
            )
        )
    return rows


def extend(root, previous, *, layouts=None):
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
            paths = sorted(root.glob("test/*/*.png"))
            test = photos(paths)
            shape = read(paths[0]).shape[:2]
            truth = [
                np.zeros(shape, bool)
                if p.parent.name == "good"
                else load_mask(root, p.parent.name, p, shape)
                for p in paths
            ]
        masks = predictions(model, train, val, test, seed)
        if layouts is not None:
            layouts[seed] = model.cells, masks["combined"]
        result[seed] = {
            name: records(mask, truth, paths) for name, mask in masks.items()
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
