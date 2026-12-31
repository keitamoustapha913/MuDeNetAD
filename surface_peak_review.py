"""Audit multiple disconnected marks on one repeated item after a local alert."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from inventory_surface import describe, fit_types, novelty, surface_features
from inventory_windows import average
from localization_metrics import load_mask
from normal_parts import item_detail
from normal_parts.data import load_normals, read
from normal_parts.logical_scan_check import count
from surface_peak_rank import fit, patches


def propose(values, points, frame, shape):
    if values.max() <= 0 or not np.isfinite(frame).all():
        return None
    mask = np.zeros((48, 48), "B")
    y, x = (points // 2).T
    mask[y, x] = values >= values.max() / 2
    if cv.connectedComponents(mask)[0] < 3:
        return None
    transform = frame.copy()
    transform[:, :2] *= 4 / 3
    return cv.warpAffine(mask.astype("f"), transform, shape[::-1]) >= 0.5


def revise(prior, candidate):
    if candidate is not None and 0 < prior.sum() < candidate.sum():
        return candidate
    return prior


def difference(ref, query, labels, types, points):
    typed = novelty(ref, query, labels, types)
    pooled = novelty(ref, query, np.zeros(len(labels)), np.zeros(len(types)))
    return average(typed - pooled, points, 5)


def audit(bank, query, poses, n, nval, seed, pair, shape):
    wide = describe(bank, n)
    inner = describe(bank, n, 50)
    learned = fit_types(wide, seed, inner)
    if learned is None:
        return None
    clf = learned[2]
    labels = clf(np.concatenate([wide, inner], 2)).ravel() > 0
    types = (
        clf(np.concatenate([describe(query, n, r) for r in (100, 50)], 2)).ravel() > 0
    )
    ref, points = surface_features(bank)
    qry, _ = surface_features(query)
    hard = patches(bank, points, difference(ref, ref, labels, labels, points).argmax(1))
    fields = difference(ref, qry, labels, types, points)
    inputs = patches(query, points, fields.argmax(1))
    scores = np.mean(
        [fit(bank, hard, labels, s)(inputs, types) for s in pair], 0
    ).reshape(-1, n)
    limit = float(scores[:nval].max())
    proposals = {}
    for i, score in enumerate(scores[nval:]):
        if score.max() <= limit:
            continue
        j = int(score.argmax())
        mask = propose(fields[(i + nval) * n + j], points, poses[i + nval, j], shape)
        if mask is not None:
            proposals[i] = mask
    return limit, proposals


def check(root):
    train = load_normals(root / "train/good")
    valid = load_normals(root / "validation/good")
    paths = sorted((root / "test").glob("*/*.png"))
    images = np.stack([read(p) for p in paths])
    for cell, params in item_detail.discover(train):
        bank, frames = item_detail.crops(train, cell, params)
        query, poses = item_detail.crops(np.concatenate([valid, images]), cell, params)
        if not np.isfinite(frames).all() or not np.isfinite(poses[: len(valid)]).all():
            continue
        for seed, pair in [(42, (42, 7)), (7, (13, 97))]:
            result = audit(
                bank, query, poses, params[0], len(valid), seed, pair, images.shape[1:3]
            )
            if result is None:
                continue
            limit, proposals = result
            rows = {}
            for i, mask in proposals.items():
                p = paths[i]
                group = p.parent.name
                truth = (
                    load_mask(root, group, p, mask.shape)
                    if group != "good"
                    else np.zeros_like(mask)
                )
                rows[group + "/" + p.stem] = count(mask, truth)
            print(json.dumps([seed, pair, limit, len(paths), rows]), flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    check(Path(sys.argv[1]))
