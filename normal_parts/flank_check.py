"""Fit once per seed and measure shared surface evidence on every collection."""

import argparse
import json
import lzma
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .data import read
from .flank import bank, learn, nick, proposal, stroke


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--nick", action="store_true")
    args = parser.parse_args()
    folder = args.folder
    folder.mkdir(exist_ok=True, parents=True)
    roots = args.roots
    for seed in (42, 7):
        net = learn(bank(roots, seed), seed, damage=nick if args.nick else stroke)
        for root in roots:
            with lzma.open(folder / f"{root.name}{seed}.xz", "wt") as f:
                json.dump(evaluate(net, root), f, allow_nan=False)
