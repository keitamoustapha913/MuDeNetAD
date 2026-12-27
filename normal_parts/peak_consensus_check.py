"""Refit only when saved upper bounds allow a new reflection warning."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .context_calibration import CalibratedPair
from .context_calibration_results import (
    ARCHIVE,
    baseline,
    describe,
    fill_silent,
    filtered,
    pooled,
    read,
)
from .data import load_normals
from .data import read as photo
from .peak_consensus import candidate, confirm_at_peak


def refit(root, offset, record, keys):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    pair = CalibratedPair(train, val, tuple(offset + s for s in (42, 7, 13, 31)))
    if pair.limits != record["limits"]:
        raise ValueError("Calibration drift")
    changes = {}
    for k in sorted(keys):
        path = root / "test" / (k + ".png")
        im = photo(path)
        _, scores = pair.evaluate(im)
        if list(map(list, scores)) != record["scores"][k]:
            raise ValueError("Score drift")
        mask = confirm_at_peak(im, pair, scores)
        if mask is not None:
            group = k.split("/")[0]
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else mask & False
            )
            changes[k] = [int(truth.sum()), int((mask & truth).sum()), int(mask.sum())]
    print(root.name, offset, sorted(keys), changes, flush=True)
    return changes


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = {Path(p).name: Path(p) for p in sys.argv[1:]}
    data = read(ARCHIVE)
    groups = {g: baseline(g) for g in (1042, 42)}
    for offset in (0, 1000):
        runs = {}
        for g, rows in groups.items():
            runs[g] = {
                name: fill_silent(
                    old, filtered(data[f"{name}_{offset}"], 2), "limit_primary"
                )
                for name, old in rows.items()
            }
        for name in rows:
            rec = data[f"{name}_{offset}"]
            keys = {
                k
                for run in runs.values()
                for k, v in run[name].items()
                if not v[2] and candidate(rec["scores"][k], rec["limits"]) is not None
            }
            if keys:
                changes = refit(roots[name], offset, rec, keys)
                for run in runs.values():
                    for k, v in changes.items():
                        if not run[name][k][2]:
                            if run[name][k][0] != v[0]:
                                raise ValueError("Truth changed")
                            run[name][k] = v
        for g, run in runs.items():
            scores = [describe(r) for r in run.values()]
            passed = sum(
                x > cut
                for row in scores
                for x, cut in zip(row[:3], (80, 85, 80), strict=True)
            )
            print(
                g, offset, passed, describe(pooled(run)), describe(run["breakfast_box"])
            )
