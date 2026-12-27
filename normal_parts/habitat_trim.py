"""Recompute the selected outlines and compare conditional and unconditional trimming."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .five_product_audit import audit
from .flank_results import read as load
from .flank_results import validate
from .habitat import (
    descriptor,
    field,
    fit,
    focused_examples,
    project,
    proposals,
    trim_options,
)
from .habitat_focus_results import ARCHIVE as SCORES
from .habitat_focus_results import before
from .habitat_focus_results import replay as focus
from .rupture_check import PAIRS

ARCHIVE = Path("normal_parts_habitat_trim.xz")


def selected(base, rows):
    return {(n, k) for n, d in rows.items() for k, v in d.items() if v != base[n][k]}


def measure(im, mask, truth):
    candidate, isolated = trim_options(im, mask)

    def count(m):
        return [int(truth.sum()), int((truth & m).sum()), int(m.sum())]

    return [count(mask), count(candidate), isolated]


def evaluate(roots, seed, pending):
    out = {}
    for root in roots:
        keys = sorted(k for n, k in pending if n == root.name)
        if not keys:
            continue
        train = [read(p) for p in sorted(root.glob("train/good/*.png"))[::4]]
        rows, sub, _, _ = focused_examples(train)
        nets = fit(rows, PAIRS[seed], 16)
        out[root.name] = {}
        for k in keys:
            path = root / "test" / (k + ".png")
            im = read(path)
            component = proposals(field(nets, descriptor(im)), sub)[2][1]
            mask = project(np.ones(im.shape[:2], bool), component, 4)
            g = path.parent.name
            truth = (
                load_mask(root, g, path, mask.shape)
                if g != "good"
                else np.zeros_like(mask)
            )
            out[root.name][k] = measure(im, mask, truth)
    return out


def replay(base, rows, data, always=False):
    if selected(base, rows) != {(n, k) for n, d in data.items() for k in d}:
        raise ValueError("Different proposed photos")
    out = {n: d.copy() for n, d in rows.items()}
    for n, d in data.items():
        for k, (old, new, isolated) in d.items():
            if old != rows[n][k] or not isinstance(isolated, bool):
                raise ValueError("Different outline")
            validate(new, old[0])
            if new[1] > old[1] or new[2] > old[2] or new[2] - new[1] > old[2] - old[1]:
                raise ValueError("Trim grew the mask")
            if isolated or always:
                out[n][k] = new
    return out


def current(seed):
    base = before(seed)
    return replay(base, focus(base, load(SCORES)[seed]), load(ARCHIVE)[seed])


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[1:]))
    records = {} if roots else load(ARCHIVE)
    for seed in PAIRS:
        base = before(seed)
        rows = focus(base, load(SCORES)[seed])
        if roots:
            records[seed] = evaluate(roots, seed, selected(base, rows))
        for always in [True, False]:
            out = replay(base, rows, records[seed], always)
            print(
                seed,
                always,
                [(n, k, out[n][k]) for n, k in sorted(selected(base, rows))],
            )
            for n, g, result in audit(out):
                if n == "all" and g == "structural_anomalies":
                    print(result)
    if roots:
        with lzma.open(ARCHIVE, "wt") as f:
            json.dump(records, f, allow_nan=False)
