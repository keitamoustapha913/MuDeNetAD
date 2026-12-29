"""Measure standalone logical Dice at the strongest healthy validation response."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .grid_context import describe
from .site_agreement_check import normal
from .site_distant_swap import DistantPairs, examples, fit
from .site_distant_swap_check import measure

MODES = ((False, False), (True, False), (True, True))


def counts(maps, limits, truth):
    masks = [
        cv.resize(mask.astype("B"), truth.shape[::-1], interpolation=cv.INTER_NEAREST)
        > 0
        for mask in maps > limits[:, None, None]
    ]
    return np.array(
        [[mask.sum(), truth.sum(), (mask & truth).sum()] for mask in masks],
        dtype=np.int64,
    )


def summarize(rows):
    p, a, h = rows.transpose(2, 0, 1)
    pooled = 200 * h.sum(0) / (p + a).sum(0)
    bad = a[:, 0] > 0
    mean = (200 * h[bad] / (p[bad] + a[bad])).mean(0)
    return pooled, mean, (h[bad] > 0).sum(0), (p[~bad] > 0).sum(0)


def run(roots):
    if len(roots) != 5 or len({root.resolve() for root in roots}) != 5:
        raise ValueError("Supply five distinct collections")
    groups = {}
    for root in roots:
        train = normal(root, "train")
        model = DistantPairs.learn(train[:-72])
        data = [
            torch.cat(
                [
                    examples(
                        model,
                        train[-72:],
                        seed,
                        spatial=spatial,
                        relocate=relocate and seed % 2 == 1,
                    )
                    for seed in range(8)
                ]
            )
            for spatial, relocate in MODES
        ]
        groups[root] = model, data
        print(root.name, "ready", flush=True)
    total = []
    for root, (model, _) in groups.items():
        nets = [
            fit([data[i] for key, (_, data) in groups.items() if key != root], seed)
            for i in range(len(MODES))
            for seed in (42, 7)
        ]
        limits = measure(model, normal(root, "validation"), nets).max((1, 2, 3))
        rows = []
        for group in ("good", "logical_anomalies"):
            for path in sorted((root / "test" / group).glob("*.png")):
                im = read(path)
                truth = (
                    np.zeros(im.shape[:2], bool)
                    if group == "good"
                    else load_mask(root, group, path, im.shape[:2])
                )
                maps = measure(model, describe(im)[None], nets)[:, 0]
                rows.append(counts(maps, limits, truth))
        print(
            root.name,
            len(rows),
            *[a.round(3).tolist() for a in summarize(np.stack(rows))],
            flush=True,
        )
        total.extend(rows)
    print(
        "all",
        len(total),
        *[a.round(3).tolist() for a in summarize(np.stack(total))],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=5, type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    run(parser.parse_args().roots)
