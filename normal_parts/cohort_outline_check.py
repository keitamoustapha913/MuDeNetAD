"""Refit the selected second-surface models and compare color outlines."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .cohort import nearby, options, outline
from .cohort_outline import eligible, trace, unusual
from .cohort_results import ARCHIVE, baseline, before
from .cohort_results import read as load
from .cohort_second import next_group
from .data import read
from .habitat import descriptor, fit
from .rupture_check import PAIRS

OUTPUT = Path("normal_parts_cohort_outline.xz")
THRESHOLDS = (2, 2.5, 3, None)


def selected(rows, data, margin=1.5, ratio=4):
    return {
        (n, k)
        for n, d in data.items()
        for k, (_, v, counts) in d["images"].items()
        if counts and eligible(v, d["limits"], counts[1], rows[n][k][2], margin, ratio)
    }


def evaluate(roots, seed, pending, data):
    out = {}
    for root in roots:
        keys = sorted(k for n, k in pending if n == root.name)
        if not keys:
            continue
        bank, sub = next_group(
            [read(p) for p in sorted(root.glob("train/good/*.png"))[::4]]
        )
        pair = fit(bank, PAIRS[seed], 16)
        around = nearby(sub)
        out[root.name] = {}
        for k in keys:
            p = root / "test" / (k + ".png")
            im = read(p)
            opts = options(pair, sub, around, descriptor(im)[around])
            mask = outline(im, opts[2][1])
            _, v, counts = data[root.name]["images"][k]
            np.testing.assert_allclose([s for s, _ in opts], v, rtol=1e-4, atol=1e-4)
            distance = unusual(im, mask)
            masks = [mask] + [trace(distance, mask, t) for t in THRESHOLDS]
            g = p.parent.name
            truth = (
                load_mask(root, g, p, mask.shape)
                if g != "good"
                else np.zeros_like(mask)
            )
            result = [[int((m & truth).sum()), int(m.sum())] for m in masks]
            if counts != result[0]:
                raise ValueError("Different context proposal")
            out[root.name][k] = result
            print(seed, root.name, k, result, flush=True)
    if pending != {(n, k) for n, d in out.items() for k in d}:
        raise ValueError("Missing selected photos")
    return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    records = {}
    for seed in PAIRS:
        rows = baseline(seed, before(seed))
        data = load(ARCHIVE)[seed]["second"]
        records[seed] = evaluate(
            list(map(Path, sys.argv[1:])), seed, selected(rows, data), data
        )
    with lzma.open(OUTPUT, "wt") as f:
        json.dump(records, f)
