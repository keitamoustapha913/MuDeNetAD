"""Train one shared surface scorer and compare global and local calibration."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import habitat as h
from .data import read
from .rupture_check import PAIRS, save


def inspect(root, labels, nets, folder):
    fields = {seed: [] for seed in nets}
    for p in sorted(root.glob("validation/good/*.png")):
        x = h.descriptor(read(p))
        for seed, pair in nets.items():
            fields[seed].append(h.field(pair, x))
    cuts = {s: h.calibrate(fs, labels) for s, fs in fields.items()}
    reports = {s: {} for s in nets}
    for path in sorted(root.glob("test/*/*.png")):
        im = read(path)
        x = h.descriptor(im)
        opts = {
            s: h.candidates(h.field(pair, x), labels, cuts[s])
            for s, pair in nets.items()
        }
        g = path.parent.name
        truth = (
            load_mask(root, g, path, im.shape[:2])
            if g != "good"
            else np.zeros(im.shape[:2], bool)
        )
        for s, props in opts.items():
            row = []
            for score, comp in props:
                counts = []
                if score > 1:
                    for pad in (0, 4, 8):
                        m = h.project(np.ones_like(truth), comp, pad)
                        counts.append([int((truth & m).sum()), int(m.sum())])
                row.append([score, counts])
            reports[s][g + "/" + path.stem] = [int(truth.sum()), row]
    for s in nets:
        save(
            folder,
            root.name,
            s,
            "shared",
            {
                "limits": cuts[s].tolist(),
                "sizes": np.bincount(labels.ravel()).tolist(),
                "images": reports[s],
            },
        )


def run(roots, folder):
    rows = []
    labels = {}
    for root in sorted(roots, key=lambda r: r.name):
        train = sorted(root.glob("train/good/*.png"))[::4]
        a, labels[root] = h.discover([read(p) for p in train])
        print(root, len(a), np.bincount(labels[root].ravel()), flush=True)
        rows.append(a)
    nets = {s: h.fit(np.concatenate(rows), pair, 16) for s, pair in PAIRS.items()}
    print("fitted", flush=True)
    for root, z in labels.items():
        inspect(root, z, nets, folder)
        print(root, "complete", flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    run(list(map(Path, sys.argv[2:])), Path(sys.argv[1]))
