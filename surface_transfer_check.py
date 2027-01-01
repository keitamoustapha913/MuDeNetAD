"""Compare damage simulations on identical crops, seeds and eligible photos."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from curved_consensus import eligible
from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.site_exposure import discover, downsample, fit
from normal_parts.warning_cache import score
from surface_peers import collect, inspect
from surface_transfer import models

MODES = ("curve", "dent", "transfer")


def check(root, seed):
    train, valid = [load_normals(root / s / "good") for s in ("train", "validation")]
    support = discover(fit(downsample(train), seed), train)
    if support is None:
        return [root.name, seed, None]
    nets = list(models(support, train, valid, seed, MODES))
    del train, valid
    rows = {}
    for key in eligible(root.name):
        path = root / "test" / (key + ".png")
        im = read(path)
        _, points, views = collect([im], support)
        results = []
        for net in nets:
            fields = net.fields(views, [-1] * len(views))
            value, mask = inspect(
                fields, points, im.shape[:2], support.scale, net.limit
            )
            results.append((value, mask))
        truth = (
            load_mask(root, path.parent.name, path, im.shape[:2])
            if path.parent.name != "good"
            else np.zeros(im.shape[:2], bool)
        )
        rows[key] = [[value, score(mask, truth)] for value, mask in results]
    return [
        root.name,
        seed,
        [support.scale, list(MODES), [m.limit for m in nets], rows],
    ]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(check(Path(sys.argv[1]), int(sys.argv[2])), allow_nan=False))
