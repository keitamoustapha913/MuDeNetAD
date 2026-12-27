"""Measure contour predictions for surviving foreground proposals."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from . import mobile_copy, mobile_polish
from .data import load_normals, read
from .mobile_residue import MobileResidue
from .site_length_results import runs
from .site_polish import proposals, sources


def evaluate(root, rows, model, copy, metric, levels, net):
    data = {}
    for k, (_, _, area) in rows.items():
        if not area:
            continue
        p = root / "test" / (k + ".png")
        im = read(p)
        for name, mask in sources(model, copy, metric, levels, im):
            if mask.sum() != area:
                continue
            opts = proposals(net, im, mask)
            truth = (
                load_mask(root, p.parent.name, p, im.shape[:2])
                if p.parent.name != "good"
                else mask & False
            )
            data[k] = [
                int(truth.sum()),
                name,
                {q: [int((v & truth).sum()), int(v.sum())] for q, v in opts.items()},
            ]
            break
    return data


def refit(root, seed, rows):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    model = MobileResidue.learn(train, val, seed)
    with torch.random.fork_rng(devices=[]):
        copy = mobile_copy.train_copy(train, model, seed)
    metric, levels = mobile_copy.learn_metric(model, copy, train)
    net = mobile_polish.learn(train, model.region, seed)
    return evaluate(root, rows, model, copy, metric, levels, net)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    with lzma.open("normal_parts_site_polish.xz") as f:
        archive = json.load(f)
    for s, (d, _) in runs().items():
        fresh = refit(root, int(s), d[root.name])
        if fresh != archive[s][root.name]:
            raise ValueError("Different contour estimates")
        print(s, len(fresh), "verified")
