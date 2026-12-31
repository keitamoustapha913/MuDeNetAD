"""Evaluate neural injury ranking with and without the strongest healthy candidates."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from inventory_surface import describe, fit_types, novelty, surface_features
from inventory_surface_check import measure
from inventory_windows import average
from localization_metrics import load_mask
from normal_parts import item_detail
from normal_parts.data import load_normals, read
from surface_peak_rank import edit, fit, patches


def candidates(ref, query, labels, types, points):
    typed = novelty(ref, query, labels, types)
    pooled = novelty(ref, query, np.zeros(len(labels)), np.zeros(len(types)))
    return average(typed - pooled, points, 5).argmax(1)


def audit(bank, query, frames, n, valid, good, truth, seed):
    wide = describe(bank, n)
    inner = describe(bank, n, 50)
    trained = fit_types(wide, seed, inner)
    if trained is None:
        return None
    model = trained[2]
    labels = model(np.concatenate([wide, inner], 2)).ravel() > 0
    types = (
        model(np.concatenate([describe(query, n, r) for r in (100, 50)], 2)).ravel() > 0
    )
    ref, points = surface_features(bank)
    qry, _ = surface_features(query)
    hard = patches(bank, points, candidates(ref, ref, labels, labels, points))
    ids = candidates(ref, qry, labels, types, points)
    inputs = patches(query, points, ids)
    rng = np.random.default_rng(815)
    edited, unaltered = zip(*(edit(im, rng) for im in query[: n * valid]), strict=True)
    records = {}
    for use in (False, True):
        rank = fit(bank, hard, labels, seed, hard_examples=use)
        scores = rank(inputs, types)
        field = np.full(qry.shape[:2], -np.inf, "f")
        field[np.arange(len(ids)), ids] = scores
        result = measure(field, points, frames, valid, good, truth)
        y = types[: n * valid]
        altered = rank(np.stack(edited), y)
        original = rank(np.stack(unaltered), y)
        result["synthetic_pairs"] = len(y)
        result["synthetic_preferred"] = int((altered > original).sum())
        result["synthetic_above_limit"] = int((altered > result["limit"]).sum())
        result["valid_max_radius"] = float(
            np.linalg.norm(points[ids[scores[: n * valid].argmax()]] - 48)
        )
        records["hard" if use else "control"] = result
    return records


def check(root):
    train = load_normals(root / "train/good")
    valid = load_normals(root / "validation/good")
    good = load_normals(root / "test/good")
    paths = sorted((root / "test/structural_anomalies").glob("*.png"))
    images = np.stack([read(p) for p in paths])
    truth = np.stack(
        [load_mask(root, p.parent.name, p, images.shape[1:3]) for p in paths]
    )
    for cell, params in item_detail.discover(train):
        bank, frames = item_detail.crops(train, cell, params)
        query, poses = item_detail.crops(
            np.concatenate([valid, good, images]), cell, params
        )
        if np.isfinite(frames).all() and np.isfinite(poses[: len(valid)]).all():
            for seed in [42, 7]:
                result = audit(
                    bank, query, poses, params[0], len(valid), len(good), truth, seed
                )
                print(json.dumps([seed, result], allow_nan=False), flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    check(Path(sys.argv[1]))
