"""Refit the selected gap networks and compare their masks on shared photos."""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_gap import discover, reduce_gray
from context_gap_vote import VoteReview
from context_quorum import combine, predictions
from context_split import partitions
from context_split_report import data
from localization_metrics import load_mask
from normal_parts.data import read
from normal_parts.warning_cache import score


def files(root):
    groups = partitions(sorted((root / "train/good").glob("*.png")))
    return groups, groups[4] + groups[5], sorted((root / "test").glob("*/*.png"))


def fit(args):
    root, offset, seed, choices = args
    groups, controls, test = files(root)
    stack = np.stack([reduce_gray(read(p)) for p in groups[offset]])
    valid = np.stack(
        [reduce_gray(read(p)) for p in sorted((root / "validation/good").glob("*.png"))]
    )
    model = VoteReview(stack, valid, discover(stack), seed)
    out = {}
    for i, path in enumerate(controls + test):
        masks = predictions(model, read(path), choices)
        if masks:
            out[i] = {k: np.flatnonzero(m) for k, m in masks.items()}
    return model.limits, out


def evaluate(root):
    records = {f: r for f, p, _, r in data() if p == root.name}
    if set(records) != {0, 2}:
        raise ValueError("Missing discovery results")
    if any(not r or not all(r[3].values()) for r in records.values()):
        return None
    tasks = [(root, f, seed, records[f][3]) for f in (0, 2) for seed in (42, 7)]
    with Pool(4) as pool:
        fitted = pool.map(fit, tasks)
    _, controls, test = files(root)
    result = {}
    for a, b in [("1", "3"), ("3", "1")]:
        rows = {}
        selected = []
        for j, (limits, sparse) in enumerate(fitted):
            split = a if j < 2 else b
            record = records[2 * (j // 2)]
            _, method, radius = record[3][split]
            expected, flags, counts = record[4][j % 2]
            indices = {i: m[split] for i, m in sparse.items() if split in m}
            truth = {i for i in flags[method]} | {
                len(controls) + i
                for i, p in enumerate(test)
                if p.parent.name + "/" + p.stem in counts[f"{method}_{radius}"]
            }
            if limits != expected or indices.keys() != truth:
                raise ValueError("Fit changed")
            selected.append((indices, counts[f"{method}_{radius}"]))
        for i, path in enumerate(controls + test):
            if not any(i in s for s, _ in selected):
                continue
            shape = read(path).shape[:2]
            key = (
                f"audit/{i}"
                if i < len(controls)
                else path.parent.name + "/" + path.stem
            )
            target = (
                np.zeros(shape, bool)
                if i < len(controls) or path.parent.name == "good"
                else load_mask(root, path.parent.name, path, shape)
            )
            masks = []
            for indices, counts in selected:
                if i in indices:
                    m = np.zeros(shape, bool)
                    m.flat[indices[i]] = True
                    if i >= len(controls) and list(score(m, target)) != counts[key]:
                        raise ValueError(key)
                    masks.append(m)
            for name, m in combine(masks).items():
                rows.setdefault(name, {})[key] = score(m, target)
        result[a + b] = rows
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(evaluate(Path(sys.argv[1])), separators=(",", ":"), allow_nan=False)
    )
