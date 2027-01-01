"""Evaluate exchanges on real object sets and an independent regrouping control."""

import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from moving_evidence_check import collect
from moving_exchange import describe, learn, probe
from normal_parts.data import load_normals, read
from normal_parts.patch_search import PatchSearch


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
    results = {}
    for seed in (42, 7):
        for control in (False, True):
            model = learn(bank, seed, control=control)
            with torch.no_grad():
                scores = model(test)
                limit = float(model(valid).max())
                alarms = [
                    p.parent.name + "/" + p.stem
                    for p, value in zip(paths, scores, strict=True)
                    if value > limit
                ]
                results[f"{seed}_{int(control)}"] = [probe(model, valid), limit, alarms]
    return [
        root.name,
        len(train),
        [search.count, search.outer, len(valid), len(paths), results],
    ]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        print(json.dumps(check(root), allow_nan=False), flush=True)
