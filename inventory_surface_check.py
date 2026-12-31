"""Measure count consistency and top surface proposals without changing live outputs."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from inventory_surface import describe, fit_types, novelty, peaks, surface_features
from localization_metrics import load_mask
from normal_parts import item_detail
from normal_parts.data import load_normals, read


def measure(scores, points, frames, valid, good, truth):
    values, positions = peaks(scores, points, frames)
    limit = float(values[:valid].max())
    indices = []
    for i, ((x, y), mask) in enumerate(
        zip(positions[valid + good :], truth, strict=True)
    ):
        if (
            np.isfinite([x, y]).all()
            and 0 <= round(y) < len(mask)
            and 0 <= round(x) < mask.shape[1]
            and mask[round(y), round(x)]
        ):
            indices.append(i)
    return {
        "top_hits": indices,
        "limit": limit,
        "good_alerts": int((values[valid : valid + good] > limit).sum()),
        "structural_alerts": np.flatnonzero(values[valid + good :] > limit).tolist(),
    }


def evaluate(root, train, cell, params):
    valid = load_normals(root / "validation/good")
    good = load_normals(root / "test/good")
    paths = sorted((root / "test/structural_anomalies").glob("*.png"))
    images = np.stack([read(p) for p in paths])
    truth = np.stack(
        [load_mask(root, p.parent.name, p, images.shape[1:3]) for p in paths]
    )
    bank, frames = item_detail.crops(train, cell, params)
    queries, poses = item_detail.crops(
        np.concatenate([valid, good, images]), cell, params
    )
    if not np.isfinite(frames).all() or not np.isfinite(poses[: len(valid)]).all():
        return None
    n = params[0]
    x, q = describe(bank, n), describe(queries, n)
    if fit_types(x, 42) is None:
        return None
    inner, extra = describe(bank, n, 50), describe(queries, n, 50)
    ref, points = surface_features(bank)
    qry, _ = surface_features(queries)

    def assess(f):
        return measure(f, points, poses, len(valid), len(good), truth)

    pooled = novelty(ref, qry, np.zeros(len(bank)), np.zeros(len(queries)))
    results = {
        "group_size": int(n),
        "pooled": assess(pooled),
        "structural_ids": [p.stem for p in paths],
    }
    for seed in [42, 7]:
        runs = {}
        for name, add, inventory in [
            ("coarse", False, True),
            ("pseudo", True, False),
            ("central", True, True),
        ]:
            support, number, model = fit_types(
                x, seed, inner if add else None, inventory=inventory
            )
            train_type = model(np.concatenate([x, inner], 2) if add else x) > 0
            query_type = model(np.concatenate([q, extra], 2) if add else q) > 0

            def count(types, expected=number):
                return int((types.sum(1) == expected).sum())

            val, test, damaged = np.split(
                query_type, [len(valid), len(valid) + len(good)]
            )
            runs[name] = {
                "mode_support": float(support),
                "expected": number,
                "train": count(train_type),
                "validation": count(val),
                "good": count(test),
                "structural": count(damaged),
            }
            if name == "central":
                typed = novelty(ref, qry, train_type.ravel(), query_type.ravel())
                runs["typed"] = assess(typed)
                runs["excess"] = assess(typed - pooled)
        results[seed] = runs
    return results


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        train = load_normals(root / "train/good")
        reports = [
            evaluate(root, train, cell, params)
            for cell, params in item_detail.discover(train)
        ]
        print(json.dumps([root.name, reports], allow_nan=False), flush=True)
        del train
