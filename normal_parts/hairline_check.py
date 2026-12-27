"""Fit shared shadow networks and audit their strongest local predictions."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import hairline as h
from .data import load_normals, read
from .mould_check import save


def observations(root, ref):
    vals = {}
    for path in sorted(
        list(root.glob("validation/good/*.png")) + list(root.glob("test/*/*.png"))
    ):
        im = read(path)
        pts = h.candidates(ref, h.gray(im))
        vals[path] = (
            pts,
            h.describe(h.sample(ref, im, pts)) if len(pts) else np.empty((0, 12), "f"),
        )
    return vals


def evaluate(root, net, vals):
    scores = {p: h.scores(net, x) for p, (_, x) in vals.items()}
    cut = np.vstack(
        [v for p, v in scores.items() if p.parent.parent.name == "validation"]
    ).max(0)
    images = {}
    for path, v in scores.items():
        if path.parent.parent.name != "test":
            continue
        im = read(path)
        opts = {}
        for j in range(len(v)):
            if (v[j] > cut).any():
                opts[str(j)] = [
                    h.outline(im, vals[path][0][j], pad) for pad in (0, 3, 6)
                ]
        g = path.parent.name
        t = (
            load_mask(root, g, path, im.shape[:2])
            if g != "good"
            else np.zeros(im.shape[:2], bool)
        )
        counts = {
            k: [[int((mask & t).sum()), int(mask.sum())] for mask in masks]
            for k, masks in opts.items()
        }
        images[g + "/" + path.stem] = [int(t.sum()), v.tolist(), counts]
    return {"cut": cut.tolist(), "images": images}


def run(roots, folder):
    rows = []
    values = {}
    for root in sorted(roots, key=lambda r: r.name):
        train = load_normals(root / "train/good")
        ref = h.reference(train)
        rows.append(h.examples(ref, train))
        del train
        values[root] = observations(root, ref)
        print(root, len(values[root]), flush=True)
    for seed in [42, 7]:
        net = h.fit(np.concatenate(rows), seed)
        for root, vals in values.items():
            save(folder, root, seed, evaluate(root, net, vals))


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    run(list(map(Path, sys.argv[2:])), Path(sys.argv[1]))
