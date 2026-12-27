"""Bound the pixels reachable under the normal surface ranking before scoring."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from localization_metrics import load_mask

from .data import read
from .flank_results import read as load
from .habitat import descriptor, focus, project, summarize
from .habitat_trim import current

ARCHIVE = Path("normal_parts_cohort_coverage.xz")


def reach(labels, weights, shape):
    order = np.argsort(-weights, kind="stable")
    mask = np.ones(shape, bool)
    return [project(mask, np.isin(labels, order[:j]), 4) for j in (1, 2, 4, 8)]


def evaluate(root):
    train = [read(p) for p in sorted(root.glob("train/good/*.png"))[::4]]
    labels, mean, sd = summarize([descriptor(im) for im in train])
    _, weights = focus(labels, mean, sd)
    shape = train[0].shape[:2]
    supports = reach(labels, weights, shape)
    rows = {}
    for path in sorted(root.glob("test/*_anomalies/*.png")):
        g = path.parent.name
        truth = load_mask(root, g, path, shape)
        rows[g + "/" + path.stem] = [
            int(truth.sum()),
            [int((truth & m).sum()) for m in supports],
        ]
    return {
        "sizes": [int(m.sum()) for m in supports],
        "pixels": int(np.prod(shape)),
        "images": rows,
    }


def report(data, base, group, missed=False):
    if base.keys() != data.keys():
        raise ValueError("Incomplete collections")
    total = []
    for n, r in data.items():
        expected = {k for k, v in base[n].items() if v[0]}
        if expected != r["images"].keys():
            raise ValueError("Different photos")
        rows = []
        for k, (truth, counts) in r["images"].items():
            if (
                truth != base[n][k][0]
                or len(counts) != 4
                or sorted(counts) != counts
                or counts[0] < 0
                or counts[-1] != truth
            ):
                raise ValueError("Invalid reachable pixels")
            if k.startswith(group + "/") and (not missed or not base[n][k][1]):
                rows.append([truth, *counts])
        total += rows
        if rows:
            yield n, summary(rows)
    if total:
        yield "all", summary(total)


def summary(rows):
    values = np.asarray(rows)
    t = values[:, :1]
    a = values[:, 1:]
    return (
        len(rows),
        (a == 0).sum(0).tolist(),
        (200 * a / (t + a)).mean(0).round(2).tolist(),
    )


if __name__ == "__main__":
    cv.setNumThreads(1)
    data = load(ARCHIVE) if len(sys.argv) == 1 else {}
    for root in map(Path, sys.argv[1:]):
        data[root.name] = evaluate(root)
        print(
            root.name,
            np.round(np.array(data[root.name]["sizes"]) / data[root.name]["pixels"], 3),
            flush=True,
        )
    for seed in ("42", "7"):
        base = current(seed)
        for g, missed in [
            ("logical_anomalies", False),
            ("structural_anomalies", False),
            ("structural_anomalies", True),
        ]:
            for n, stats in report(data, base, g, missed):
                print(seed, g, missed, n, stats)
    if len(sys.argv) > 1:
        with lzma.open(ARCHIVE, "wt") as f:
            json.dump(data, f)
