"""Fit one network across collections and count candidate pixels on each image."""

import json
import lzma
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import mould
from .data import load_normals, read


def evaluate(root, net, ref):
    cut = mould.calibrate(net, ref, load_normals(root / "validation/good"))
    images = {}
    for path in sorted(root.glob("test/*/*.png")):
        im = read(path)
        pts, values = mould.evidence(net, ref, im)
        opts = {}
        for mode in ("both", "neural", "contrast"):
            j = mould.select(values, cut, mode)
            if j is not None:
                opts[mode] = mould.outline(ref, im, pts[j])
        g = path.parent.name
        t = (
            load_mask(root, g, path, im.shape[:2])
            if g != "good"
            else np.zeros(im.shape[:2], bool)
        )
        images[g + "/" + path.stem] = [
            int(t.sum()),
            values.tolist(),
            {k: [int((v & t).sum()), int(v.sum())] for k, v in opts.items()},
        ]
    return {"cut": cut.tolist(), "images": images}


def save(folder, root, seed, record):
    folder.mkdir(exist_ok=True, parents=True)
    with lzma.open(folder / f"{root.name}{seed}.xz", "wt") as f:
        json.dump(record, f, allow_nan=False)


def run(roots, folder, seed, held_out=None):
    refs = {}
    rows = []
    for root in sorted(roots, key=lambda r: r.name):
        train = load_normals(root / "train/good")
        refs[root] = mould.reference(train)
        if root != held_out:
            rows.append(mould.examples(refs[root], train))
    net = mould.fit(np.concatenate(rows), seed)
    for root, ref in refs.items():
        if held_out is None or held_out == root:
            save(folder, root, seed, evaluate(root, net, ref))


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--held-out", type=Path)
    args = parser.parse_args()
    if args.held_out and (args.held_out not in args.roots or len(args.roots) < 2):
        parser.error("Choose a held-out root from two or more collections")
    run(args.roots, args.folder, args.seed, args.held_out)
