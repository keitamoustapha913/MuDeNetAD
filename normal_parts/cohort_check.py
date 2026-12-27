"""Evaluate shared normal-patch training on simulated exchanges and real products."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import cohort as c
from .data import read
from .habitat import descriptor, focused_examples, limits
from .rupture_check import PAIRS, save


def challenge(pair, x):
    # One fixed cyclic exchange avoids self-pairs and uses the same rows in all arms.
    shuffled = x.copy()
    shuffled[:, :16] = np.roll(x[:, :16], 1, axis=0)
    difference = c.response(pair, shuffled) - c.response(pair, x)
    return [int((difference > 0).sum()), int((difference == 0).sum()), len(x)]


def evaluate(root, folder, sub, nets):
    rng = np.random.default_rng(42)
    around = c.nearby(sub)
    cal = {k: [] for k in nets}
    rows = []
    for path in sorted(root.glob("validation/good/*.png")):
        x = descriptor(read(path))
        rows.append(x[sub][rng.integers(sub.sum(), size=128)])
        for k, pair in nets.items():
            opts = c.options(pair, sub, around, x[around])
            cal[k].append([v for v, _ in opts] or [0] * 3)
    cuts = {k: limits(vals) for k, vals in cal.items()}
    reports = {
        k: {
            "limits": cuts[k].tolist(),
            "comparison": challenge(pair, np.concatenate(rows)),
            "images": {},
        }
        for k, pair in nets.items()
    }
    for path in sorted(root.glob("test/*/*.png")):
        im = read(path)
        patches = descriptor(im)[around]
        props = {}
        for k, pair in nets.items():
            opts = c.options(pair, sub, around, patches)
            values = [v for v, _ in opts] or [0] * 3
            mask = c.outline(im, opts[2][1]) if values[2] > cuts[k][2] else None
            props[k] = values, mask
        g = path.parent.name
        t = (
            load_mask(root, g, path, im.shape[:2])
            if g != "good"
            else np.zeros(im.shape[:2], bool)
        )
        for k, (values, mask) in props.items():
            counts = (
                [int((t & mask).sum()), int(mask.sum())] if mask is not None else None
            )
            reports[k]["images"][g + "/" + path.stem] = [int(t.sum()), values, counts]
    for (seed, mode), report in reports.items():
        save(folder, root.name, seed, mode, report)
        print(root.name, seed, mode, report["comparison"], flush=True)


def run(roots, folder):
    roots = sorted(roots, key=lambda r: r.name)
    banks = []
    surfaces = []
    for root in roots:
        train = [read(p) for p in sorted(root.glob("train/good/*.png"))[::4]]
        rows, sub, _, _ = focused_examples(train)
        banks.append(rows)
        surfaces.append(sub)
        del train
        print(root.name, sub.sum(), flush=True)
    nets = {}
    for mode in c.MODES:
        for seed, seeds in PAIRS.items():
            nets[seed, mode] = [c.train(banks, s, mode) for s in seeds]
            print(mode, seed, flush=True)
    for j, root in enumerate(roots):
        evaluate(
            root,
            folder,
            surfaces[j],
            {k: [p[j] for p in pair] for k, pair in nets.items()},
        )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    run(list(map(Path, sys.argv[2:])), Path(sys.argv[1]))
