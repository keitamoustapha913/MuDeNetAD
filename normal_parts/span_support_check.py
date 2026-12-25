"""Refit the linked route and audit width conflicts and simulated validation traces."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .data import load_normals, read
from .linked_scan import LinkedScan
from .logical_scan_check import count
from .role_vacancy_check import GROUPS
from .span_support import KINDS, Support, traces


def quartile_rule(batch):
    """Round the upper quartile to an object count and check for gaps."""
    low, high = torch.quantile(batch, torch.tensor([0.25, 0.75]), dim=1)
    return torch.where(high < 0.5, 2, torch.where(high >= 1.5, 3, (low < 0.5).long()))


@torch.no_grad()
def probe(model, val, rows):
    b = model.base
    g = b.continuity
    x = traces(
        g, [g.sample(im, row)[1] for im, row in zip(val, rows["val"], strict=True)]
    )
    broken = x.clone()
    n = x.shape[1]
    broken[:, n // 5 : 4 * n // 5] = 0
    batch = torch.cat([x, broken, torch.zeros_like(x), x + x.roll(1, 0)])
    classes = model.net(batch[:, None]).argmax(1)
    med = batch.median(1).values * g.width
    lo, hi = b.span.width
    baseline = torch.where(med < lo, 2, torch.where(med > hi, 3, 0))

    def matrix(y):
        return [torch.bincount(v, minlength=4).tolist() for v in y.chunk(4)]

    return {
        "network": matrix(classes),
        "median": matrix(baseline),
        "quartile": matrix(quartile_rule(batch)),
    }


def run(root, seed, cache=None):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    if cache is None:
        detector = learn_landmarks(train, seed, refine=True)

        def locate(im):
            return np.column_stack(detector.locate(im))

        rows = {
            "radius": getattr(detector, "radius", 3),
            "train": np.stack([locate(im) for im in train]),
            "val": np.stack([locate(im) for im in val]),
        }
    else:
        rows = cache
    model = Support.learn(LinkedScan.learn(train, val, rows, seed), seed)
    if model is None:
        raise ValueError("No supported linked model")
    images = {}
    quartile = {}
    for group in GROUPS:
        for i, path in enumerate(sorted((root / "test" / group).glob("*.png"))):
            im = read(path)
            row = locate(im) if cache is None else rows[group][i]
            result = model.inspect(im, row)
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            proposal = None
            if result:
                kind, expected, mask = result
                gap = model.base.continuity
                trace = traces(gap, [gap.sample(im, row)[1]])
                quartile[group + "/" + path.stem] = KINDS[quartile_rule(trace).item()]
                proposal = [kind, expected, count(mask, truth)]
            images[group + "/" + path.stem] = [int(truth.sum()), proposal]
    return {"probe": probe(model, val, rows), "images": images, "quartile": quartile}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(run(args.root, args.seed), allow_nan=False, separators=(",", ":")))
