"""Measure stable inventory learning with a shuffled training control."""

import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from moving_balance import decisions, fit
from moving_evidence_check import collect
from moving_exchange import describe, probe
from normal_parts.data import load_normals, read
from normal_parts.patch_search import PatchSearch


def evaluate(bank, valid, test, paths):
    results = {}

    def keys(flags):
        return [
            p.parent.name + "/" + p.stem
            for p, flag in zip(paths, flags, strict=True)
            if flag
        ]

    for seed in (42, 7):
        for control in (False, True):
            model = fit(bank, seed, control=control)
            limit, floor, raw, trusted = decisions(model, bank, valid, test)

            def matches(x, model=model):
                bins = model.assignments(x).argmax(-1)
                counts = torch.nn.functional.one_hot(bins, len(model.expected)).sum(1)
                return int((counts == model.expected.round()).all(1).sum())

            results[f"{seed}_{int(control)}"] = [
                model.expected.tolist(),
                matches(bank),
                matches(valid),
                probe(model, valid),
                limit,
                floor,
                keys(raw),
                keys(trusted),
            ]
    return results


def check(root):
    train = load_normals(root / "train/good")
    search = PatchSearch.learn(train)
    if search is None:
        return [root.name, len(train), None]

    def features(images):
        return describe(collect(images, search)[1][:, : search.count])

    bank = features(train)
    valid = features(load_normals(root / "validation/good"))
    paths = sorted((root / "test").glob("*/*.png"))
    test = features(read(p) for p in paths)
    return [
        root.name,
        len(train),
        [
            search.count,
            search.outer,
            len(valid),
            len(paths),
            evaluate(bank, valid, test, paths),
        ],
    ]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        print(json.dumps(check(root), allow_nan=False), flush=True)
