"""Measure whether shared center predictions help the fixed-site counting stage."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .five_product_audit import metrics
from .site_beacon import crops, fit, locate
from .site_mass import learn
from .site_pose import Pose, align
from .site_pose import fit as fit_pose
from .site_pose_check import transform
from .site_route import discover_route, peaks_at


def test_views(root):
    rng = np.random.default_rng(16)
    for path in sorted(root.glob("test/*/*.png")):
        group = path.parent.name
        if group not in ("good", "logical_anomalies"):
            continue
        im = read(path)
        target = (
            load_mask(root, group, path, im.shape[:2])
            if group != "good"
            else np.zeros(im.shape[:2], bool)
        )
        moved, mat = transform(im, rng)
        shifted = (
            cv.warpAffine(
                target.astype("B"), mat, im.shape[1::-1], flags=cv.INTER_NEAREST
            )
            > 0
        )
        yield group, im, target, moved, shifted


def rows(points):
    return np.pad(points, ((0, 0), (0, 0), (1, 0)))


def assess(root, train, pop, sites, net, seed):
    model = learn(train, sites, seed, True, True)
    data = list(test_views(root))
    for method in ("original", "shared"):

        def positions(ims, method=method):
            if method == "original":
                return peaks_at(ims, pop.radius, pop.count)
            return rows(locate(net, ims, pop))

        with torch.random.fork_rng(devices=[]):
            pose = Pose(sites, pop.radius, *fit_pose(sites, positions(train), seed))
        for i, label in [(1, "native"), (3, "moved")]:
            counts = []
            for sample, row in zip(data, positions([v[i] for v in data]), strict=True):
                pos = pose.locations([row])[0]
                mask = align(model, pose.matrix(pos)).predict(sample[i])[2]
                truth = sample[i + 1]
                counts.append(
                    (
                        sample[0],
                        [int(truth.sum()), int((mask & truth).sum()), int(mask.sum())],
                    )
                )
            print(root.name, seed, method, label, metrics(counts, 80), flush=True)


def check(roots):
    groups = []
    for root in roots:
        train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
        mode, pop, sites = discover_route(train, val)
        print(root.name, mode, flush=True)
        if mode == "spatial":
            continue
        points = peaks_at(train, pop.radius, pop.count)[:, :, 1:]
        groups.append((root, train, pop, sites, points, mode))
    for seed in (42, 7):
        net = fit(
            [crops(train, p, pop.radius, seed) for _, train, pop, _, p, _ in groups],
            seed,
        )
        for root, train, pop, sites, _, mode in groups:
            if mode == "stationary":
                assess(root, train, pop, sites, net, seed)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    check(map(Path, sys.argv[1:]))
