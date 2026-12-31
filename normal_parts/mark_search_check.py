"""Audit candidate coverage separately from the decision to raise an alarm."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import mark_contrast
from .data import load_normals, read
from .mark_search import edits, proposals, ranked, rankfit, samples
from .material_marks import WIDE_CANDIDATES, discover, ratings, scan
from .material_marks_check import arc_edits


def counts(hits, truth):
    return [int(any(truth[y, x] for (x, y, _), _ in hits[:n])) for n in (1, 5, 12, 24)]


def compare(hits, truth, nets):
    return {
        name: counts(group, truth)
        for name, group in {
            "color": hits[0],
            "brightness": hits[1],
            **{f"color_{seed}": ranked(net, hits[0]) for seed, net in nets.items()},
            **{seed: ranked(net, hits[0] + hits[1]) for seed, net in nets.items()},
        }.items()
    }


def totals(rows):
    return (
        {k: np.sum([r[k] for r in rows], axis=0).tolist() for k in rows[0]}
        if rows
        else {}
    )


def audit(root, *, contrast=False):
    search = mark_contrast.proposals if contrast else proposals
    train = load_normals(root / "train/good")
    region = discover(train)
    if region is None:
        return None

    def pairs(images, seed):
        return edits(images, arc_edits(region[0], images, seed=seed))

    bank = list(samples(region, pairs(train, 815), search))
    if not bank:
        return None
    nets = {str(seed): rankfit(*zip(*bank), seed) for seed in (42, 7)}
    if any(net is None for net in nets.values()):
        return None

    def measure(im, mask, *, calibrated=False):
        if contrast:
            hits = search(im, region)
            result = {"contrast": counts(hits, mask)}
            for k, net in nets.items():
                ordered = ranked(net, hits)
                result[k] = counts(ordered, mask)
                if calibrated:
                    score = ratings(net, [ordered[0][1]])[0] if ordered else -np.inf
                    alarm = int(score > max(validation[k]))
                    result[f"alarm_{k}"] = [alarm, alarm * result[k][0]]
            return result
        groups = [
            scan(im, *region, candidates=WIDE_CANDIDATES, brightness=b)
            for b in (False, True)
        ]
        return compare(groups, mask, nets)

    def peaks(images):
        result = {k: [] for k in nets}
        for im in images:
            patches = [p for _, p in search(im, region)]
            for k, net in nets.items():
                result[k].append(
                    float(max(ratings(net, patches))) if patches else -np.inf
                )
        return result

    good = load_normals(root / "test/good")
    validation = peaks(load_normals(root / "validation/good"))
    test = peaks(good)
    alarms = {k: sum(v > max(validation[k]) for v in test[k]) for k in nets}
    painted = []
    shaded = []
    for paint, shade, mask in pairs(good, 3291):
        painted.append(measure(paint, mask))
        shaded.append(measure(shade, mask))
    group = "structural_anomalies"
    real = {}
    for path in sorted((root / "test" / group).glob("*.png")):
        im = read(path)
        mask = load_mask(root, group, path, im.shape[:2])
        real[path.stem] = measure(im, mask, calibrated=True)
    return {
        "patches": len(bank),
        "healthy": len(good),
        "alarms": alarms,
        "paint": totals(painted),
        "shade": totals(shaded),
        "structural": totals(list(real.values())),
        "details": real,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--contrast", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {root.name: audit(root, contrast=args.contrast) for root in args.roots},
            allow_nan=False,
        )
    )
