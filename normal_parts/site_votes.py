"""Replay two historical sets of healthy pseudo-labels with fixed evaluation inputs."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .extent_mass_results import read as archive
from .five_product_audit import metrics
from .mass_count import classify
from .site_beacon import centers, crops, fit, responses
from .site_beacon_pose import rows, test_views
from .site_mass import learn
from .site_pose import Pose
from .site_pose import fit as fit_pose
from .site_rebase import groups, observation
from .site_route import peaks_at
from .site_set import site_centers


def refine(net, images, r, points):
    maps = responses(net, images, r)
    return np.stack([centers(m, p, r) for m, p in zip(maps, points, strict=True)])


def replay(roots):
    selected = list(
        groups(
            (
                root,
                load_normals(root / "train/good"),
                load_normals(root / "validation/good"),
            )
            for root in roots
        )
    )
    mobile, stationary = selected
    if mobile[-1] != "mobile" or stationary[-1] != "stationary":
        raise ValueError("Supply the mobile collection followed by the stationary one")
    root, train, pop, _, _, _ = stationary
    saved = {key: np.asarray(value) for key, value in archive("site_votes").items()}
    base = saved["earlier"]
    sites = site_centers(base)
    data = list(test_views(root))
    native = [v[1] for v in data]
    raw = peaks_at(native, pop.radius, pop.count)[:, :, 1:]
    for seed in (42, 7):
        first = crops(mobile[1], saved["mobile"], mobile[2].radius, seed)
        sets = [
            crops(train, saved[key], pop.radius, seed) for key in ("earlier", "later")
        ]
        print(
            seed,
            "changed crops and masks",
            [int(np.any(x != y, (1, 2)).sum()) for x, y in zip(*sets, strict=True)],
            flush=True,
        )
        occ = learn(train, sites, seed, True, True)
        for label, samples in zip(("earlier", "later"), sets, strict=True):
            net = fit([first, samples], seed)
            # Hold the candidates used by the pose estimator fixed across both fits.
            points = refine(net, train, pop.radius, base)
            with torch.random.fork_rng(devices=[]):
                pose = Pose(sites, pop.radius, *fit_pose(sites, rows(points), seed))
            result = []
            for (group, im, truth, _, _), p in zip(
                data, refine(net, native, pop.radius, raw), strict=True
            ):
                model, active, ratio = observation(pose, occ, im, p)
                mask = model.outline(active, classify(occ.net, ratio))
                result.append(
                    (
                        group,
                        [int(truth.sum()), int((mask & truth).sum()), int(mask.sum())],
                    )
                )
            print(seed, label, metrics(result, 80), flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    replay(map(Path, sys.argv[1:]))
