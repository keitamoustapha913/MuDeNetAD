"""Inspect a new moving surface against healthy crops and compare calibrations."""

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


class PeerReview:
    def __init__(self, support, peers, net):
        self.support = support
        self.peers = peers
        self.net = net

    @classmethod
    def fit(cls, train, valid, seed):
        support = discover(fit(downsample(train), seed), train)
        if support is None:
            return None
        owners, _, tiles = collect(train, support)
        _, _, held = collect(valid, support)
        if len(tiles) < 10 or not len(held):
            return None
        peers = Peers(tiles, owners)
        net = learn(dataset(peers, tiles, owners, seed), seed, True)
        model = cls(support, peers, net)
        model.calibrate(tiles, owners, held)
        return model

    def fields(self, tiles, owners):
        return [
            v for x in self.peers.inputs(tiles, owners) for v in responses(self.net, x)
        ]

    def offsets(self, tiles, owners):
        # Rotated copies index the same original crop.
        idx = self.peers.match(tiles, owners, 32) % len(self.peaks)
        return self.peaks[idx].mean(1)

    def calibrate(self, tiles, owners, held):
        self.peaks = np.array(list(map(peak, self.fields(tiles, owners))))
        other = [-1] * len(held)
        val = np.array(list(map(peak, self.fields(held, other))))
        raw = np.r_[self.peaks, val]
        baseline = np.r_[self.offsets(tiles, owners), self.offsets(held, other)]
        self.limit = float(raw.max())
        self.adjusted = float((raw - baseline).max())

    def options(self, image):
        _, points, views = collect([image], self.support)
        shape = image.shape[:2]
        if not len(views):
            return [np.zeros(shape, bool) for _ in range(2)]
        owners = [-1] * len(views)
        fields = self.fields(views, owners)
        offsets = self.offsets(views, owners)
        raw = inspect(fields, points, shape, self.support.scale, self.limit)[1]
        keep = [
            (f, p)
            for f, p, z in zip(fields, points, offsets, strict=True)
            if peak(f) - z > self.adjusted
        ]
        adjusted = inspect(
            [f for f, _ in keep], [p for _, p in keep], shape, self.support.scale, 0.0
        )[1]
        return [raw, adjusted]

    def predict(self, image, prior):
        return prior if prior.any() else self.options(image)[0]


def check(root, seed):
    train, valid = [load_normals(root / s / "good") for s in ("train", "validation")]
    model = PeerReview.fit(train, valid, seed)
    if model is None:
        return [root.name, seed, None]
    rows = {}
    keys = eligible(root.name)
    for k in keys:
        path = root / "test" / (k + ".png")
        im = read(path)
        masks = model.options(im)
        if any(m.any() for m in masks):
            truth = (
                load_mask(root, path.parent.name, path, im.shape[:2])
                if path.parent.name != "good"
                else np.zeros(im.shape[:2], bool)
            )
            rows[k] = [score(m, truth) for m in masks]
    return [root.name, seed, [len(keys), model.limit, model.adjusted, rows]]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for seed in map(int, sys.argv[2:]):
        print(json.dumps(check(Path(sys.argv[1]), seed), allow_nan=False), flush=True)
