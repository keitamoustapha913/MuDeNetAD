"""Compare the same simulated damage with and without healthy peer residuals."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from curved_consensus import eligible
from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.site_curved import peak
from normal_parts.site_exposure import discover, downsample, fit
from normal_parts.warning_cache import score
from surface_peers import Peers, collect, dataset, inspect, learn, responses


def run(root, seed):
    train, valid = [load_normals(root / s / "good") for s in ("train", "validation")]
    support = discover(fit(downsample(train), seed), train)
    if support is None:
        return [root.name, seed, None]
    owners, _, tiles = collect(train, support)
    _, _, held = collect(valid, support)
    del train, valid
    peers = Peers(tiles, owners)
    data = dataset(peers, tiles, owners, seed)
    nets = [learn(data, seed, paired) for paired in (False, True)]
    del data
    limits = [0.0, 0.0]
    for batch, sources in [(tiles, owners), (held, [-1] * len(held))]:
        for inputs in peers.inputs(batch, sources):
            for i, net in enumerate(nets):
                limits[i] = max(
                    limits[i], float(max(map(peak, responses(net, inputs))))
                )
    rows = {}
    for key in eligible(root.name):
        path = root / "test" / (key + ".png")
        im = read(path)
        _, points, views = collect([im], support)
        pred = []
        batches = list(peers.inputs(views, [-1] * len(views)))
        for net, limit in zip(nets, limits, strict=True):
            fields = [f for b in batches for f in responses(net, b)]
            pred.append(
                [
                    inspect(fields, points, im.shape[:2], support.scale, v)
                    for v in (limit, 0.0)
                ]
            )
        truth = (
            load_mask(root, path.parent.name, path, im.shape[:2])
            if path.parent.name != "good"
            else np.zeros(im.shape[:2], bool)
        )
        rows[key] = [
            [strength, score(mask, truth), score(all_regions, truth)]
            for ((strength, mask), (_, all_regions)) in pred
        ]
    return [root.name, seed, [support.scale, len(tiles), len(held), limits, rows]]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(run(Path(sys.argv[1]), int(sys.argv[2])), allow_nan=False))
