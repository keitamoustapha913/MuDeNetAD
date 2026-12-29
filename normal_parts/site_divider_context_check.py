"""Probe a hidden boundary on normal images and repeat discovery after rotation."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import site_divider_context as context
from . import site_stable_cells as stable
from .data import load_normals, read


def small(images):
    return np.stack(
        [cv.resize(im, (96, 96), interpolation=cv.INTER_AREA) for im in images]
    )


def check(root, rotate):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    paths = sorted(root.glob("test/*/*.png"))
    test = np.stack([read(p) for p in paths])
    if rotate:
        train, val, test = (
            np.rot90(group, -1, axes=(1, 2)) for group in (train, val, test)
        )
    tr, va, te = map(small, (train, val, test))
    for seed in (42, 7):
        layout = stable.StableCells.learn(tr, va, seed)
        if layout is None:
            print(seed, "no layout")
            continue
        cells = layout.cells
        edges = list(context.regions(cells, test.shape[1:3], tr.shape[1]))
        training = np.stack([context.profiles(im, edges) for im in train])
        validation = np.stack([context.profiles(im, edges) for im in val])
        net = context.fit(training, seed)
        print(
            seed,
            len(cells),
            "cells, median / shifted / matched",
            context.probe(net, training, validation),
        )
        masks = stable.learned_edges(stable.fit_edges(tr, cells, seed), cells, va, te)
        for im, path, mask in zip(test, paths, masks, strict=True):
            weak = context.missing(cells, mask)
            if weak is None:
                continue
            field = context.predict(net, context.profiles(im, edges), weak)
            out = context.outline(im.shape[:2], edges, weak, field)
            if rotate:
                out = np.rot90(out)
            group = path.parent.name
            if group == "good":
                print(group, path.name, "healthy alarm")
            else:
                target = load_mask(root, group, path, out.shape)
                print(
                    group,
                    path.name,
                    round(
                        float(200 * (out & target).sum() / (out.sum() + target.sum())),
                        2,
                    ),
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--rotate", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    check(args.root, args.rotate)
