"""Learn foreign surface outlines from procedurally shaded inserts in normal crops."""

import argparse
import json
import lzma
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .discontinuity import SurfaceNet
from .fine_surface_check import evaluate_detector


def insert(crop, rng):
    n = len(crop)
    y, x = np.mgrid[:n, :n].astype("f")
    y, x = y - rng.uniform(0.25, 0.75) * n, x - rng.uniform(0.25, 0.75) * n
    angle = rng.uniform(-np.pi, np.pi)
    u = x * np.cos(angle) + y * np.sin(angle)
    v = y * np.cos(angle) - x * np.sin(angle)
    length = rng.uniform(0.15, 0.6) * n
    radius = rng.uniform(0.07, 0.32) * n
    power = rng.choice([2, 4, 8])
    mask = ((u / length) ** power + (v / radius) ** power < 1).astype("f")
    if rng.random() < 0.25:
        mask[(u * u + v * v) < (0.55 * min(radius, length)) ** 2] = 0
    # Highlights follow a random direction and repeat at random intervals.
    phase = (u + rng.uniform(-1, 1) * v) * rng.uniform(0.4, 2.4)
    shine = (0.5 + 0.5 * np.cos(phase)) ** rng.uniform(1, 5)
    shine *= rng.uniform(0.25, 1)
    noise = cv.resize(rng.uniform(size=(12, 12)).astype("f"), (n, n))
    shade = (0.18 + 0.75 * noise + shine).clip(0, 1.4)
    base = rng.uniform(0.15, 1, size=3)
    if rng.random() < 0.5:
        base = np.sort(base)
    base = base / base.max() * rng.uniform(70, 245)
    paint = (shade[..., None] * base + shine[..., None] * rng.uniform(0, 100)).clip(
        0, 255
    )
    alpha = cv.GaussianBlur(mask, (5, 5), rng.uniform(0.4, 1.3))
    return np.uint8(crop * (1 - alpha[..., None]) + paint * alpha[..., None]), mask


@dataclass
class Insert:
    net: SurfaceNet
    limits: dict

    @classmethod
    def learn(cls, train, val, seed):
        net = SurfaceNet.learn(train, seed, steps=850, damage=insert, clean_every=3)
        scores = np.stack([cls.peaks(net.raw(im)) for im in val])
        return cls(net, {"high": scores.max(0).tolist()})

    @staticmethod
    def peaks(raw):
        return [float(cv.blur(raw, (n, n)).max()) for n in (3, 7, 11)]

    def masks(self, image):
        raw = self.net.raw(image)
        score = cv.resize(raw, image.shape[1::-1])
        out = {}
        for n, high in zip((3, 7, 11), self.limits["high"], strict=True):
            seed = cv.resize(cv.blur(raw, (n, n)), image.shape[1::-1]) > max(high, 0)
            if not seed.any():
                continue
            for threshold in (-2, 0, 2):
                _, labels = cv.connectedComponents(np.uint8(score > threshold))
                keep = np.unique(labels[seed])
                mask = np.isin(labels, keep[keep != 0])
                out[f"{n}_{threshold}"] = mask
        return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    model = Insert.learn(
        *(
            load_normals(args.root / group / "good")
            for group in ("train", "validation")
        ),
        args.seed,
    )
    record = evaluate_detector(args.root, model)
    with lzma.open(args.out / f"{args.seed}.json.xz", "xt") as stream:
        json.dump(record, stream, allow_nan=False)
