"""Fit once per seed and measure shared surface evidence on every collection."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .flank import bank, learn, proposal, read


def evaluate(net, root):
    cal = [
        proposal(net, read(p))[0] for p in sorted(root.glob("validation/good/*.png"))
    ]
    images = {}
    for p in sorted(root.glob("test/*/*.png")):
        stats, mask = proposal(net, read(p))
        group = p.parent.name
        truth = (
            load_mask(root, group, p, mask.shape) if group != "good" else mask & False
        )
        images[group + "/" + p.stem] = [
            int(truth.sum()),
            int((truth & mask).sum()),
            int(mask.sum()),
            stats,
        ]
    return {"cal": cal, "images": images}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    folder = Path(sys.argv[1])
    folder.mkdir(exist_ok=True, parents=True)
    roots = list(map(Path, sys.argv[2:]))
    for seed in (42, 7):
        net = learn(bank(roots, seed), seed)
        for root in roots:
            with lzma.open(folder / f"{root.name}{seed}.xz", "wt") as f:
                json.dump(evaluate(net, root), f, allow_nan=False)
