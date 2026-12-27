"""Fit on four normal surface groups per collection and evaluate matched controls."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import multisurface as m
from .data import read
from .rupture_check import PAIRS, save


def evaluate(root, folder, nets):
    cal = {s: [] for s in nets}
    for p in sorted(root.glob("validation/good/*.png")):
        x = m.descriptor(read(p))
        for s, models in nets.items():
            cal[s].append([v for v, _ in m.observations(x, models)])
    cuts = {s: np.max(v, 0) for s, v in cal.items()}
    images = {s: {} for s in nets}
    for p in sorted(root.glob("test/*/*.png")):
        im = read(p)
        x = m.descriptor(im)
        choices = {}
        for s, models in nets.items():
            opts = m.observations(x, models)
            choices[s] = [
                (v, m.c.outline(im, mask) if v[2] > limit[2] else None)
                for (v, mask), limit in zip(opts, cuts[s], strict=True)
            ]
        g = p.parent.name
        truth = (
            load_mask(root, g, p, im.shape[:2])
            if g != "good"
            else np.zeros(im.shape[:2], bool)
        )
        for s, opts in choices.items():
            images[s][g + "/" + p.stem] = [
                int(truth.sum()),
                [
                    [
                        v,
                        [int((mask & truth).sum()), int(mask.sum())]
                        if mask is not None
                        else None,
                    ]
                    for v, mask in opts
                ],
            ]
    for s in nets:
        save(
            folder,
            root.name,
            s,
            "multi",
            {"limits": cuts[s].tolist(), "images": images[s]},
        )
    print(root.name, "evaluated", flush=True)


def run(roots, folder):
    banks = []
    surfaces = {}
    for root in sorted(roots, key=lambda r: r.name):
        train = [read(p) for p in sorted(root.glob("train/good/*.png"))[::4]]
        surfaces[root] = []
        for bank, mask in m.groups(train):
            surfaces[root].append((len(banks), mask, m.c.nearby(mask)))
            banks.append(bank)
        print(root.name, len(banks), flush=True)
    nets = {s: m.shared(banks, seeds) for s, seeds in PAIRS.items()}
    print("fitted", flush=True)
    for root, groups in surfaces.items():
        evaluate(
            root,
            folder,
            {
                s: [(models[i], mask, around) for i, mask, around in groups]
                for s, models in nets.items()
            },
        )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    run(list(map(Path, sys.argv[2:])), Path(sys.argv[1]))
