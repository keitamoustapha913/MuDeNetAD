"""Measure region selection and whole-class expansion at identical alarm rates."""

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
from normal_parts.live_evaluate import score
from normal_parts.logical_scan_check import count
from piece_graph import Compatibility, describe, masks
from profile_vote import resize


def exchange_accuracy(model, data):
    original = model.score(data)
    rng = np.random.default_rng(42)
    donors = rng.permutation(len(data))
    label = data[:, -8:].argmax(1)
    same = np.arange(len(data))
    for k in np.unique(label):
        ids = rng.permutation(np.flatnonzero(label == k))
        same[ids] = np.roll(ids, 1)
    result = []
    for choice in [donors, same]:
        synthetic = data.copy()
        synthetic[:, 22:] = data[choice, 22:]
        score = model.score(synthetic)
        result.append(float(np.mean((score > original) + 0.5 * (score == original))))
    return result


def check(root, same_type=False):
    def load(paths):
        return np.stack([cells(read(p)) for p in paths])

    train = load(sorted((root / "train/good").glob("*.png")))
    valid = load(sorted((root / "validation/good").glob("*.png")))
    paths = sorted((root / "test").glob("*/*.png"))
    test = load(paths)
    shape = read(paths[0]).shape[:2]
    output = {}
    for seed in [42, 7]:
        encoder = Appearance.fit(train, seed)

        def graphs(batch, encoder=encoder):
            labels = encoder.assign(batch).argmax(-1)
            return [describe(x, y) for x, y in zip(batch, labels, strict=True)]

        training = [row for _, row in graphs(train)]
        validation = np.concatenate([row for _, row in graphs(valid)])
        query = graphs(test)
        output[seed] = {}
        for context in [False, True]:
            model = Compatibility.fit(training, seed, context, same_type=same_type)
            limit = float(model.score(validation).max())
            rows = {"piece": {}, "class": {}}
            for p, (ids, features) in zip(paths, query, strict=True):
                selected = masks(ids, features, model.score(features), limit)
                group = p.parent.name
                truth = (
                    load_mask(root, group, p, shape)
                    if group != "good"
                    else np.zeros(shape, bool)
                )
                for name, mask in zip(rows, selected, strict=True):
                    rows[name][group + "/" + p.stem] = count(resize(mask, shape), truth)
            trial = {
                "limit": limit,
                "training_pieces": sum(map(len, training)),
                "valid_pieces": len(validation),
            }
            if same_type:
                control = Compatibility.fit(training, seed, context)
                trial["exchange"] = {
                    "any": exchange_accuracy(control, validation),
                    "matched": exchange_accuracy(model, validation),
                }
            for name, r in rows.items():
                trial[name] = {
                    g: score(r, g)
                    for g in ("logical_anomalies", "structural_anomalies", "combined")
                }
                trial[name]["alerts"] = {k: v for k, v in r.items() if v[2]}
            output[seed]["neighbors" if context else "geometry"] = trial
    return output


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    same_type = sys.argv[1:2] == ["--same-type"]
    for root in map(Path, sys.argv[2:] if same_type else sys.argv[1:]):
        print(
            json.dumps([root.name, check(root, same_type)], allow_nan=False), flush=True
        )
