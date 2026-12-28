"""Measure hidden-center errors independently of real defect labels."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import site_exposure
from .data import load_normals, read
from .site_missing_role import Missing, complete, fractions, layouts, locate
from .site_role_map import Roles


def hidden_errors(model, full):
    """Mean distance for each nonempty, incomplete visibility pattern."""
    k = len(model.mean)
    errors = []
    # Enumerate small groups and sample a fixed set for large inventories.
    rng = np.random.default_rng(59)
    if k <= 8:
        patterns = [(bits & (1 << np.arange(k))) > 0 for bits in range(1, 2**k - 1)]
    else:
        patterns = [
            rng.permutation(np.arange(k)) < rng.integers(1, k) for _ in range(256)
        ]
    for visible in patterns:
        seen = np.broadcast_to(visible, full.shape[:2])
        points = np.where(seen[..., None], full, model.mean)
        predictions = [points] + [
            complete(net, model.mean, model.roles.support.scale, points, seen)
            for net in model.models
        ]
        errors.append(
            [np.linalg.norm((full - q)[~seen], axis=1).mean() for q in predictions]
        )
    return np.mean(errors, axis=0)


def check(root, seed):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    support = site_exposure.discover(
        site_exposure.fit(site_exposure.downsample(train), seed), train
    )
    roles = Roles.learn(support, train, val, seed)
    model = Missing.learn(roles, train, val, seed)
    if model is None:
        print(root.name, seed, "no model")
        return
    full = layouts(val, roles)
    if len(full):
        print(
            root.name,
            seed,
            len(full),
            "mean, linear, neural",
            hidden_errors(model, full),
        )
    for group in ("good", "logical_anomalies", "structural_anomalies"):
        rows = []
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            obs = locate(im, roles)
            rows.append(
                [
                    obs is not None and len(obs[0]) < roles.count,
                    (fractions(im, roles) < model.limits).any(),
                    model.options(im, np.zeros(im.shape[:2], bool))[-1].any(),
                ]
            )
        print(group, len(rows), "count, coverage, joint", np.sum(rows, axis=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    for root in parser.parse_args().roots:
        for seed in (42, 7):
            check(root, seed)
