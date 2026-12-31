"""Infer attachment labels from texture supports and estimated wire paths."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import path_palette, texture_supports
from . import row_partner as rp
from .data import read


def association(samples, observations):
    votes = defaultdict(Counter)
    for pts, obs in zip(samples, observations, strict=True):
        if not pts or obs is None:
            return None
        a, b = map(int, rp.targets(pts, obs))
        n = len(pts[0][0])
        votes[n, 0, a][b] += 1
        votes[n, 1, b][a] += 1
    mapping = {}
    for key, counts in votes.items():
        value, n = counts.most_common(1)[0]
        if 2 * n <= sum(counts.values()):
            return None
        mapping[key] = value
    if any(mapping.get((n, 1 - side, j)) != i for (n, side, i), j in mapping.items()):
        return None
    return mapping


def runner_up(scores):
    """Strongest secondary attachment on either end of the connection."""
    return float(max(np.sort(side)[-2] for side in scores))


def observation(crop, path, views, project=True):
    if path is None or len(views) != 2:
        return None
    start, patch = crop
    _, y, width = path
    y = (y.reshape(-1, 2).mean(1) - 0.5) / 2
    pos = np.array([np.median(y[:7]), np.median(y[-7:])])
    ends = []
    for x, (_, h, o, u, _) in zip(
        (start - 6, start + patch.shape[1] + 5), views, strict=True
    ):
        center = o[1]
        if project:
            if abs(u[0]) < 1e-6:
                return None
            center += (x - o[0]) * u[1] / u[0]
        ends.append([x, center - h / 2, center + h / 2])
    strip = abs(np.arange(len(patch))[:, None] - y[None, :]) < width / 4
    return np.array(ends), [(pos, None)], strip


def prepare(root, support_seed):
    images = [read(p) for p in sorted(root.glob("train/good/*.png"))]
    votes, lookup = texture_supports.train(images, support_seed)
    if lookup is None:
        return None
    turn = int(np.argmax(votes))
    images = [np.rot90(im, turn) for im in images]
    crop = texture_supports.cropper(lookup)
    crops = [crop(im) for im in images]
    if any(c is None for c in crops):
        return None
    prior = path_palette.palette(crops)
    cut = float(
        np.percentile(
            np.stack([texture_supports.small(im).max(2) for im in images]), 40
        )
    )

    def extract(im, c):
        small = texture_supports.small(im)
        boxes = rp.rectangles(small, cut)
        views = (
            [rp.align(small, b, j) for j, b in enumerate(boxes)]
            if len(boxes) == 2
            else []
        )
        path = path_palette.discover(c, prior)
        return small, c, path, views

    examples = [extract(im, c) for im, c in zip(images, crops, strict=True)]
    if not all(vs for *_, vs in examples):
        return None
    params = rp.layout([v for *_, vs in examples for v in vs])
    if not params:
        return None
    samples = [rp.parts(im, vs, params) for im, _, _, vs in examples]
    return (
        turn,
        max(votes) / len(images),
        examples,
        params,
        samples,
        lambda im: extract(im, crop(im)),
    )


def collect(root, support_seed=42):
    data = prepare(root, support_seed)
    if data is None:
        return None
    turn, rate, examples, _, samples, extract = data
    records = {}
    for mode, project, tail in (
        ("center", False, 0.01),
        ("projected", True, 0.01),
        ("narrow", True, 0.025),
    ):
        train = [
            (small, observation(c, path, vs, project), None)
            for small, c, path, vs in examples
        ]
        obs = [o for _, o, _ in train]
        mapping = association(samples, obs)
        if not mapping:
            return None
        conflicts = 0
        for pts, o in zip(samples, obs, strict=True):
            i, j = rp.targets(pts, o)
            conflicts += int(mapping[len(pts[0][0]), 0, i] != j)

        def load(file, project=project):
            orig = read(file)
            im = np.rot90(orig, turn)
            small, c, path, vs = extract(im)
            return small, observation(c, path, vs, project), orig.shape[:2]

        result = rp.evaluate(
            root,
            turn,
            rate,
            train,
            load,
            association_fn=association,
            runner_up=runner_up,
            tail=tail,
        )
        records[mode] = {
            "conflicts": conflicts,
            "record": result,
        }
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--support-seed", type=int, default=42)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: collect(r, args.support_seed) for r in args.roots},
            separators=(",", ":"),
            allow_nan=False,
        )
    )
