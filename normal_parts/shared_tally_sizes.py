"""Audit the image alarm by annotated area after fitting on healthy inputs."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .shared_atlas import profiles, train
from .shared_atlas_report import batch, testset
from .shared_tally import neighbors
from .shared_tally_report import auc


def summarize(scores, limit, truth, groups, area):
    good = groups == "good"
    large = truth.sum(1) > area.sum() * 0.05
    for group in ("logical_anomalies", "structural_anomalies"):
        for size, use in [("small", ~large), ("large", large)]:
            selected = (groups == group) & use
            if selected.any():
                yield (
                    group,
                    size,
                    int(selected.sum()),
                    int((scores[selected] > limit).sum()),
                    round(100 * auc(scores, selected, good), 3),
                )


def run(roots):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Provide five distinct roots")
    banks = [batch(sorted((root / "train/good").glob("*.png"))[:96]) for root in roots]
    for j, root in enumerate(roots):
        valid = batch(sorted((root / "validation/good").glob("*.png")))
        x, y, g, area = testset(root)
        for seed in (42, 7):
            net = train([a for i, a in enumerate(banks) if i != j], seed)
            ref = profiles(net, banks[j])
            limit = neighbors(ref, profiles(net, valid))[0].max().item()
            scores = neighbors(ref, profiles(net, x))[0].numpy()
            for row in summarize(scores, limit, y, g, area):
                print(root.name, seed, *row, flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    run(list(map(Path, sys.argv[1:])))
