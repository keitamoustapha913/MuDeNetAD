"""Audit learned component identities and positions on healthy collections."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from . import site_exposure
from .data import load_normals
from .site_role_map import Roles, distinct, features, fit_roles, labels, samples


def alignment(reference, other, count):
    """Match arbitrary role indices and report agreement inside the region."""
    matrix = np.bincount(count * reference + other, minlength=count**2).reshape(
        count, count
    )
    r, c = linear_sum_assignment(-matrix)
    return matrix[r, c].sum() / matrix.sum()


def geometry(model, train, val, seed):
    k = model.count
    p, _ = features(samples(train, model.support), k, model.support.scale)
    v, _ = features(samples(val, model.support), k, model.support.scale)
    y, x = np.where(model.region)
    coords = np.c_[x, y]
    reference = model.positions[y, x]
    mean = p.mean((0, 1))
    unit = max(1, np.sqrt(p.var((0, 1)).mean()))
    for name in ("shared", "per_axis", "shuffled", "rotated"):
        scale = p.std((0, 1)).clip(min=1) if name == "per_axis" else unit

        def transform(a, scale=scale, name=name):
            norm = (a - mean) / scale
            return norm[..., ::-1] * [1, -1] if name == "rotated" else norm

        net = fit_roles(transform(p), seed, name == "shuffled")
        print(
            name,
            "distinct",
            *[int(distinct(labels(net, transform(group))).sum()) for group in (p, v)],
            "of",
            len(p),
            len(v),
            "matched fraction",
            alignment(reference, labels(net, transform(coords)), k),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    for root in parser.parse_args().roots:
        train, val = [
            load_normals(root / group / "good") for group in ("train", "validation")
        ]
        t = site_exposure.downsample(train)
        for seed in (42, 7):
            support = site_exposure.discover(site_exposure.fit(t, seed), train)
            model = Roles.learn(support, train, val, seed)
            if model is None:
                print(root.name, seed, "no model")
                continue
            print(
                root.name,
                seed,
                "expected counts",
                model.expected,
                model.count - model.expected,
                "agreement",
                model.accuracy,
                "shuffled",
                model.shuffled,
            )
            geometry(model, train, val, seed)
