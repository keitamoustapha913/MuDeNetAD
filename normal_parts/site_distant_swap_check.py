"""Hold out each product from neural training and evaluate both swaps and real defects."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .grid_context import describe
from .site_agreement_check import normal, overlap, win
from .site_distant_swap import DistantPairs, examples, fit, scores, swaps


def measure(model, grids, nets):
    return scores(model.features(grids), nets).reshape(-1, *grids.shape[:3])


def check(roots, *, spatial=False, relocate=False):
    if len(roots) != 5 or len({root.resolve() for root in roots}) != 5:
        raise ValueError("Supply five distinct collections")
    groups = {}
    for root in roots:
        train = normal(root, "train")
        model = DistantPairs.learn(train[:-72])
        data = torch.cat(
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
        groups[root] = model, data
        print(root.name, "prepared", len(train), flush=True)

    for root, (model, _) in groups.items():
        others = [data for key, (_, data) in groups.items() if key != root]
        nets = [fit(others, s) for s in (42, 7)]
        healthy = normal(root, "test")
        moved, mask, donor = swaps(healthy, 918)
        intact = measure(model, healthy, nets)
        changed = measure(model, moved, nets)
        paired = win((changed - intact[:, donor])[:, mask]).mean(1)
        recall = np.mean(
            [overlap(changed[:, j], truth) for j, truth in enumerate(mask)], 0
        )
        print(root.name, "swap", len(mask), paired, recall, flush=True)
        val = normal(root, "validation")
        limit = measure(model, val, nets).max((1, 2, 3))
        alarms = (intact.max((2, 3)) > limit[:, None]).sum(1)
        real = []
        hits = []
        for path in sorted(root.glob("test/logical_anomalies/*.png")):
            im = read(path)
            truth = load_mask(root, path.parent.name, path, im.shape[:2])
            maps = measure(model, describe(im)[None], nets)[:, 0]
            real.append(overlap(maps, truth))
            region = (
                cv.resize(truth.astype("f"), (16, 16), interpolation=cv.INTER_AREA) > 0
            )
            hits.append(((maps > limit[:, None, None]) & region).any((1, 2)))
        print(
            root.name,
            "logical",
            len(real),
            np.mean(real, 0),
            "hits",
            np.sum(hits, 0),
            "alarms",
            alarms,
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--relocate", action="store_true")
    parser.add_argument("--spatial", action="store_true")
    parser.add_argument("roots", nargs=5, type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    args = parser.parse_args()
    check(args.roots, spatial=args.spatial, relocate=args.relocate)
