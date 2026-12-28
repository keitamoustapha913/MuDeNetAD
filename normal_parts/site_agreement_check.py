"""Rotate the held-out product and measure context swaps and logical pixel localization."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .grid_context import describe
from .site_agreement import Agreement, fit, scores, spatial_fit


def normal(root, group):
    return np.stack(
        [describe(read(path)) for path in sorted((root / group / "good").glob("*.png"))]
    )


def prepare(root):
    model = Agreement(normal(root, "train"))
    return model, model.pairs(normal(root, "validation"))


def win(delta):
    return (delta > 0) + 0.5 * (delta == 0)


def overlap(s, truth, *, original_area=None):
    # Count true pixels inside the highest-scoring tenth of cells, sharing ties.
    z = s.reshape(len(s), -1)
    k = round(z.shape[1] / 10)
    cut = np.partition(z, -k, axis=1)[:, [-k]]
    above = z > cut
    tied = z == cut
    pred = above + tied * ((k - above.sum(1)) / tied.sum(1))[:, None]
    weights = cv.resize(
        truth.astype("f"), s.shape[:0:-1], interpolation=cv.INTER_AREA
    ).flatten()
    if original_area is not None:
        return (pred @ weights) * (truth.size / weights.size) / original_area
    return pred @ weights / weights.sum()


def run(roots, *, spatial=False):
    if len(set(roots)) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Supply five distinct collections")
    groups = {}
    for root in roots:
        groups[root] = prepare(root)
        print(root.name, "ready", flush=True)
    for root, (model, pairs) in groups.items():
        train = [v for r, (_, v) in groups.items() if r != root]
        nets = [
            fit(train, seed, mixed=mixed) for mixed in (False, True) for seed in (42, 7)
        ]
        if spatial:
            nets.extend(spatial_fit(train, seed) for seed in (42, 7))
        z = scores(pairs, nets)
        print(
            root.name,
            "swap",
            len(pairs),
            win(z[:, :, 1] - z[:, :, 0]).mean((1, 2, 3)),
            flush=True,
        )
        print(
            root.name,
            "move",
            len(pairs),
            win(z[:, :, 2] - z[:, :, 0]).mean((1, 2, 3)),
            flush=True,
        )
        val = z[:, :, 0]
        mean = val.mean(1)
        std = val.std(1).clip(0.01)
        rows = []
        for path in sorted(root.glob("test/logical_anomalies/*.png")):
            im = read(path)
            s, broken = scores(model.features(im), nets).swapaxes(0, 1)
            truth = load_mask(root, path.parent.name, path, im.shape[:2])
            rows.append(
                [
                    overlap(s, truth),
                    overlap((s - mean) / std, truth),
                    overlap(broken, truth),
                ]
            )
        print(root.name, "real", len(rows), np.mean(rows, 0), flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=5, type=Path)
    parser.add_argument("--spatial", action="store_true")
    args = parser.parse_args()
    run(args.roots, spatial=args.spatial)
