"""Measure spatially adjusted proposals before inspecting benchmark labels."""

import argparse
import json
import lzma
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .data import read
from .flank_pair import Adjusted, calibrate, candidates


def evaluate(nets, root, keys):
    paths = sorted(root.glob("train/good/*.png"))
    models = [
        Adjusted(net, (read(p) for p in paths[:: max(1, len(paths) // 48)]))
        for net in nets
    ]
    cuts = calibrate(
        models, (read(p) for p in sorted(root.glob("validation/good/*.png")))
    )
    images = {}
    for k in sorted(keys):
        p = root / "test" / (k + ".png")
        ratios, union, common = candidates(models, read(p), cuts)
        truth = (
            load_mask(root, p.parent.name, p, union.shape)
            if p.parent.name != "good"
            else union & False
        )
        images[k] = [
            int(truth.sum()),
            ratios,
            [[int((mask & truth).sum()), int(mask.sum())] for mask in (union, common)],
        ]
    return {"images": images, "cuts": [c.tolist() for c in cuts]}


if __name__ == "__main__":
    from .flank import bank, learn, nick
    from .flank_results import previous

    torch.set_num_threads(1)
    cv.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    folder = args.folder
    folder.mkdir(exist_ok=True, parents=True)
    roots = args.roots
    seeds = (13, 31) if args.fresh else (42, 7)
    nets = [learn(bank(roots, s), s, damage=nick) for s in seeds]
    rows = [previous(s) for s in ("42", "7")]
    for root in roots:
        keys = {k for row in rows for k, v in row[root.name].items() if not v[2]}
        data = evaluate(nets, root, keys)
        with lzma.open(folder / f"{root.name}.xz", "wt") as f:
            json.dump(data, f, allow_nan=False)
