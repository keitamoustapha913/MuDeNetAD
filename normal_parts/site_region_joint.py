"""Evaluate the same patch classifier on multiple discovered layouts."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .five_product_audit import metrics
from .site_region_presence import Region, align, fit, measure, outline, regions, samples


def joint(data, seed, shuffle=False):
    # Balance the sample pools, assigning distinct labels to each layout and its background.
    pools = [x.transpose(1, 0, 2, 3).reshape(len(x[0]), -1, x.shape[-1]) for x in data]
    rng = np.random.default_rng(seed)
    n = min(a.shape[1] for a in pools)
    x = np.concatenate([a[:, rng.choice(a.shape[1], n, replace=False)] for a in pools])
    if shuffle:
        x = rng.permutation(x.reshape(-1, x.shape[-1])).reshape(x.shape)
    return fit(x[None], seed)


def run(roots, seed):
    data = []
    groups = []
    for root in roots:
        train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
        model = Region.learn(train, val, seed)
        if model is not None:
            masks = regions(model.box, model.tracks)
            group = samples((align(im, model.tracks)[0] for im in train), masks, seed)
            groups.append((root, model, val, sum(x.shape[1] for x in data)))
            data.append(group)
        del train
    if len(groups) < 2:
        raise ValueError("Need at least two accepted layouts")
    shared = joint(data, seed)
    shuffled = joint(data, seed, True)
    for root, model, val, offset in groups:

        def score(im, model=model, offset=offset):
            x, shift = align(im, model.tracks)
            return np.stack(
                [
                    measure(net, x, model.core, start)
                    for net, start in (
                        (model.model, 0),
                        (shared, offset),
                        (shuffled, offset),
                    )
                ]
            ), shift

        bank = np.stack([score(im)[0] for im in val])
        low = bank.min(0)
        margin = 2 * low - np.median(bank, axis=0)
        experiments = [[] for _ in range(6)]
        for path in sorted(root.glob("test/*/*.png")):
            im = read(path)
            s, shift = score(im)
            g = path.parent.name
            truth = (
                load_mask(root, g, path, im.shape[:2])
                if g != "good"
                else np.zeros(im.shape[:2], bool)
            )
            for rows, flags in zip(
                experiments, np.concatenate([s < low, s < margin]), strict=True
            ):
                mask = outline(im.shape[:2], model.box, model.tracks, shift, flags)
                rows.append(
                    (g, (int(truth.sum()), int((mask & truth).sum()), int(mask.sum())))
                )
        for i, rows in enumerate(experiments):
            print(
                root.name,
                seed,
                ("minimum", "margin")[i // 3],
                ("separate", "joint", "shuffled")[i % 3],
                metrics([(g, r) for g, r in rows if g != "structural_anomalies"], 80),
                metrics([(g, r) for g, r in rows if g != "logical_anomalies"], 85),
                flush=True,
            )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for seed in (42, 7):
        run(list(map(Path, sys.argv[1:])), seed)
