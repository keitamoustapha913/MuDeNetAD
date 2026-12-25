"""Compare normal scene totals against shuffled, random and raw measurement controls."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .cell_totals import (
    CellTotals,
    ChangeType,
    describe,
    footprint,
    interventions,
    totals,
)
from .dense_paste_check import images
from .role_vacancy_check import GROUPS


def fields(model, val, test):
    normal, _, delta = model.evaluate(val)
    score, signed, _ = model.evaluate(test)
    ratio = delta.sum(1).var(0) / delta.var(0).sum(0).clamp_min(1e-8)
    return normal.tolist(), ratio.tolist(), score, signed


def check(root, seed):
    def normal(split):
        return np.stack([describe(im) for _, im in images(root, split + "/good")])

    train = normal("train")
    val = normal("validation")
    paths = []
    grids = []
    for group in GROUPS:
        for path, im in images(root, "test/" + group):
            paths.append(path)
            grids.append(describe(im))
    shape = im.shape[:2]
    test = np.stack(grids)
    x = torch.from_numpy(train).flatten(1, 2)
    raw = CellTotals(
        torch.zeros(x.size(-1)),
        torch.ones(x.size(-1)),
        torch.nn.Identity(),
        x.mean(0),
        x.sum(1).std(0).clamp_min(0.001),
    )
    models = {
        "raw": raw,
        "random": CellTotals.fit(train, seed, steps=0),
        "shuffled": CellTotals.fit(train, seed, shuffled=True),
        "learned": CellTotals.fit(train, seed),
    }
    results = {name: fields(model, val, test) for name, model in models.items()}
    model = models["learned"]
    training = interventions(train, seed)
    classifier = ChangeType.fit(totals(model, training), seed)
    thresholds, _ = classifier.classify(totals(model, val))
    decisions, missing = classifier.classify(totals(model, test))
    region = footprint(model.evaluate(val)[2], shape)
    good = test[[p.parent.name == "good" for p in paths]]
    probe = interventions(good, 114)
    probe_score, probe_missing = classifier.classify(totals(model, probe))
    stress = np.stack([probe_score, probe_missing], 1).reshape(7, len(good), 2)
    rows = {}
    for i, path in enumerate(paths):
        group = path.parent.name
        truth = (
            load_mask(root, group, path, shape)
            if group != "good"
            else np.zeros(shape, bool)
        )
        maps = {}
        for name, (_, _, score, signed) in results.items():
            field = cv.resize(signed[i], shape[::-1])
            mask = field > max(0.0, field.max() * 0.5)
            maps[name] = [float(score[i]), int((mask & truth).sum()), int(mask.sum())]
        maps["region"] = [
            decisions[i],
            int((region & truth).sum()),
            int(region.sum()),
            missing[i],
        ]
        rows[group + "/" + path.stem] = [int(truth.sum()), maps]
    return {
        "stress": stress.tolist(),
        "normal": thresholds,
        "validation": {k: v[0] for k, v in results.items()},
        "ratios": {k: v[1] for k, v in results.items()},
        "images": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: check(r, args.seed) for r in args.roots},
            allow_nan=False,
            separators=(",", ":"),
        )
    )
