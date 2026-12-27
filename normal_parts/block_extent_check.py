"""Compare footprint learning under exactly the same image alarm."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .bag_decoder import learn
from .block_alarm import decode
from .block_extent import examples, fit, predict
from .extent_mass_results import read
from .link_check import collect


def measure(root, paths, shape, fields, old):
    records = {}
    for i, p in enumerate(paths):
        key = p.parent.name + "/" + p.stem
        truth = (
            load_mask(root, p.parent.name, p, shape)
            if p.parent.name != "good"
            else np.zeros(shape, bool)
        )
        t, prior = old["images"][key]
        if t != truth.sum():
            raise ValueError("Different annotations")
        results = {}
        for name, (field, ratio) in fields.items():
            grid = field[i]
            full = cv.resize(grid, shape[::-1])
            mask = full > ratio * grid.max()
            counts = [int((mask & truth).sum()), int(mask.sum())]
            if name.startswith("old") and counts != prior["all" + name[3:]][1:]:
                raise ValueError(
                    f"Prior mask counts changed for {root.name} {key} {name}"
                )
            results[name] = counts
        records[key] = results
    if records.keys() != old["images"].keys():
        raise ValueError("Different photo sets")
    return records


def run(paths):
    prior = read("block_joint")
    roots = sorted(map(Path, paths), key=lambda p: p.name)
    if [r.name for r in roots] != sorted(prior):
        raise ValueError("Supply all five products")
    boxes = []
    regions = []
    batches = []
    for root in roots:
        train, query, n, photos, shape = collect(root)
        pair, edits, x = examples(train, query)
        boxes.append(pair)
        regions.append(edits)
        batches.append((photos, shape, x[n:]))
        print(root.name, "features", flush=True)
    models = {s: (learn(boxes, s, 4), fit(boxes, s), fit(regions, s)) for s in (42, 7)}
    result = {}
    for i, root in enumerate(roots):
        photos, shape, x = batches[i]
        fields = {}
        for s, (base, box, region) in models.items():
            raw = decode(base, x)
            fields["old" + str(s)] = (raw, 0.5)
            fields["wide" + str(s)] = (raw, 0.25)
            fields["prob" + str(s)] = (-np.expm1(-raw), 0.5)
            fields["square" + str(s)] = (predict(box, x), 0.5)
            fields["region" + str(s)] = (predict(region, x), 0.5)
            other = fit(regions[:i] + regions[i + 1 :], s)
            fields["transfer" + str(s)] = (predict(other, x), 0.5)
        result[root.name] = measure(root, photos, shape, fields, prior[root.name])
        print(root.name, "scored", flush=True)
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    data = run(sys.argv[1:])
    with lzma.open("normal_parts_block_extent.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
