"""Practice removing and bending walls around recurring openings in good images."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .fine_surface_check import evaluate_detector
from .fragment_search import FragmentSearch
from .local_break import reduce
from .opening_scan import discover, train_net


def rim_sample(images, entry, rng, active, *, bend=False):
    idx, center, area, _, _ = entry
    scale = rng.uniform(0.9, 1.1)
    transform = cv.getRotationMatrix2D(tuple(center), rng.uniform(0, 360), scale)
    x, y = rng.uniform(21, 43, 2)
    transform[:, 2] += [x, y] - center
    tile = cv.warpAffine(images[idx], transform, (64, 64), borderMode=cv.BORDER_REFLECT)
    if not active:
        return tile, np.zeros((64, 64), "f")
    radius = scale * np.sqrt(area / np.pi)
    v, u = np.mgrid[:64, :64].astype("f")
    angle = rng.uniform(-np.pi, np.pi)
    a = (u - x) * np.cos(angle) + (v - y) * np.sin(angle)
    b = (v - y) * np.cos(angle) - (u - x) * np.sin(angle)
    r = np.hypot(u - x, v - y) / radius
    arc = np.abs(np.arctan2(b, a))
    width = rng.uniform(0.20, 1.65)
    support = (arc < width) & (r < rng.uniform(1.48, 1.95)) & (r > 0.53)
    if bend and rng.random() < 0.5:
        # Displace a segment along its normal, leaving the other side intact.
        d = rng.uniform(-0.65, 0.65) * radius
        warped = cv.remap(
            tile,
            u + float(d * np.cos(angle)),
            v + float(d * np.sin(angle)),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REFLECT,
        )
        fill = warped.astype("f")
    else:
        color = np.median(tile[r < 0.55], axis=0)
        fill = color + rng.uniform(-12, 12) + rng.normal(0, 2, (64, 64, 1))
    alpha = cv.GaussianBlur(support.astype("f"), (5, 5), rng.uniform(0.3, 0.9))
    delta = fill - tile
    target = alpha * ((np.linalg.norm(delta, axis=2) - 22) / 45).clip(0, 1)
    return np.uint8((tile + alpha[..., None] * delta).clip(0, 255)), target.astype("f")


class RimScan(FragmentSearch):
    @classmethod
    def learn(cls, train, val, seed, *, bend=False, steps=800):
        from functools import partial

        images = [reduce(im) for im in train]
        entries = discover(images)
        if not entries:
            return None
        with torch.random.fork_rng(devices=[]):
            net = train_net(
                images,
                entries,
                seed,
                steps,
                mine=True,
                sampler=partial(rim_sample, bend=bend),
            )
        model = cls(net, 0.625)
        for group, ims in (("train", train), ("val", val)):
            model.limits[group] = np.max(
                [model.score(im)[1] for im in ims], axis=0
            ).tolist()
        return model


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    root = Path(sys.argv[2])
    model = RimScan.learn(
        *(load_normals(root / group / "good") for group in ("train", "validation")),
        seed,
        bend="--bend" in sys.argv[4:],
    )
    if model is None:
        raise ValueError("No recurring openings")
    with lzma.open(Path(sys.argv[3]) / f"{seed}.json.xz", "xt") as stream:
        json.dump(evaluate_detector(root, model), stream, allow_nan=False)
