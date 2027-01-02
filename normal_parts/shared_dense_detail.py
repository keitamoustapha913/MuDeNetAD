"""Recheck occupancy at higher resolution with a frozen low-resolution detector."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_dense_objects import choose, encode, fit, layout, objects, outlines
from .shared_dense_route import fit_shared
from .shared_dense_slots import grid, load_collections
from .shared_dense_transfer import metrics


def summary(root, seed, name, masks, truth, labels):
    for kind in ("logical", "structural", "combined"):
        ii = [
            i
            for i, l in enumerate(labels)
            if l == "good" or l == kind + "_anomalies" or kind == "combined"
        ]
        values = metrics(
            [masks[i].astype("f") for i in ii], [truth[i] for i in ii], 0.5
        )
        yield f"{root.name} {seed} {name} {kind} {values.split(' ', 2)[2]}"


def segment(net, proposal, images):
    return np.concatenate(
        [
            proposal.segment(encode(net, x.astype("f") / 127.5 - 1))
            for x in np.array_split(images, 1 + len(images) // 8)
        ]
    )


def count_only(masks, ids, n):
    result = []
    for mask in masks:
        pts = objects(mask)[0]
        x, y = np.rint(pts).astype(int).T
        counts = np.bincount(ids[y, x], minlength=n)
        result.append((counts[ids] == 0) | ((counts[ids] > 1) & mask))
    return np.stack(result)


def evaluate(root, train, models):
    paths = sorted(root.glob("train/good/*.png"))[: len(train)]
    valid = sorted(root.glob("validation/good/*.png"))
    test = sorted(root.glob("test/*/*.png"))
    features = np.concatenate([train, [grid(read(p)) for p in valid]])
    labels = [p.parent.name for p in test]
    images = None
    for seed, shared in models.items():
        for name, net in [
            ("chroma", None),
            ("random", fit(train, seed, 0)),
            ("shared", shared),
        ]:
            p = choose(encode(net, features), len(train))
            if p is None:
                yield f"{root.name} {seed} {name} inactive"
                continue
            if images is None:
                images = np.stack(
                    [
                        cv.resize(im, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)
                        for im in map(read, paths + valid + test)
                    ]
                )
                shape = tuple(i * 2 for i in images.shape[1:3])
                truth = [
                    np.zeros(shape, bool)
                    if l == "good"
                    else load_mask(root, l, path, shape)
                    for path, l in zip(test, labels, strict=True)
                ]
            masks = segment(net, p, images)
            matches = sum(len(objects(m)[0]) == p.count for m in masks[: len(train)])
            yield f"{root.name} {seed} {name} count {p.count} matches {matches}"
            if not matches:
                continue
            result = layout(masks, len(train), p.count)
            if result is None:
                continue
            ids, ratios = result
            held = len(features)
            pred = outlines(masks, ids, ratios, held)[held:]
            count = count_only(masks[held:], ids, p.count)
            yield from summary(root, seed, name + "_count", count, truth, labels)
            yield from summary(root, seed, name + "_area", pred, truth, labels)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[1:]))
    cols = load_collections(roots)
    models = {s: fit_shared(cols, s) for s in (42, 7)}
    for root, train in zip(roots, cols, strict=True):
        for line in evaluate(root, train, models):
            print(line, flush=True)
