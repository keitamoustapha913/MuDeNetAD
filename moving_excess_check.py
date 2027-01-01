"""Refit normal inventories and save overlap counts only for proposed changes."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask
from moving_evidence import fit, strengths
from moving_evidence_check import collect
from moving_excess import Attribution, selected
from normal_parts.data import load_normals, read
from normal_parts.patch_search import PatchSearch
from normal_parts.warning_cache import score


def evaluate(root, paths, shape, search, bank, vp, vx, tp, tx):
    k = search.count
    width = 4 * round(search.outer * max(shape) / 192) + 1
    results = {}
    for seed in (42, 7):
        model = Attribution(bank, k, width, seed)
        net = fit(bank, k, seed, False)
        valid = strengths(net, vx)
        observed = strengths(net, tx)
        limit = float(np.sort(valid)[:, -k - 1].max())
        methods = {}
        for name, cutoff, values in [
            ("rank", float(vp[:, k, 2].max()), tp[:, :, 2]),
            ("validation", limit, observed),
            ("confident", max(0.5, limit), observed),
        ]:
            rows = {}
            for i, path in enumerate(paths):
                ids = selected(values[i], k, cutoff)
                if ids is None:
                    continue
                masks = model.outlines(shape, tp[i], tx[i], ids)
                group = path.parent.name
                truth = (
                    load_mask(root, group, path, shape)
                    if group != "good"
                    else np.zeros(shape, bool)
                )
                rows[group + "/" + path.stem] = {
                    label: score(mask, truth) for label, mask in masks.items()
                }
            methods[name] = [cutoff, rows]
        results[str(seed)] = [model.expected.tolist(), methods]
    return [root.name, len(bank), k, len(valid), len(paths), results]


def check(root):
    train = load_normals(root / "train/good")
    search = PatchSearch.learn(train)
    if search is None:
        return None
    _, bank = collect(train, search)
    vp, vx = collect(load_normals(root / "validation/good"), search)
    paths = sorted((root / "test").glob("*/*.png"))
    tp, tx = collect((read(p) for p in paths), search)
    return evaluate(root, paths, train.shape[1:3], search, bank, vp, vx, tp, tx)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(check(Path(sys.argv[1])), allow_nan=False))
