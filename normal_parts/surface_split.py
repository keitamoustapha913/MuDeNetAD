"""Learn breaks in surface continuity from normal landmark crops alone."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .area_landmarks import learn_landmarks
from .data import load_normals
from .fine_surface_check import evaluate_detector
from .surface_relief import ReliefNet, crops, project, viewscores


def split(image, rng):
    # Displace texture on either side of a curved incision, exposing a new edge.
    n = len(image)
    y, x = np.indices((n, n), dtype="f")
    cx, cy = rng.uniform(0.25, 0.75, 2) * n
    angle = rng.uniform(-np.pi, np.pi)
    c, s = np.cos(angle), np.sin(angle)
    u = (x - cx) * c + (y - cy) * s
    v = -(x - cx) * s + (y - cy) * c
    length = rng.uniform(6, 32)
    width = rng.uniform(1, min(length, 15))
    jitter = cv.resize(rng.standard_normal((6, 6)).astype("f"), (n, n))
    v = v + u**2 * rng.uniform(-0.02, 0.02) + jitter * rng.uniform(0.2, 2)
    d = np.hypot(u / length, v / width) + 0.1 * jitter
    inside = np.clip((1 - d) * width, 0, 1)
    amount = (
        np.exp(-np.abs(v) / width) * (abs(u) < length) * np.sign(v) * rng.uniform(1, 8)
    )
    moved = cv.remap(
        image,
        np.float32(x + s * amount),
        np.float32(y - c * amount),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REFLECT,
    ).astype("f")
    shift = rng.uniform(-0.65, 0.25) * moved + rng.normal(0, 14, 3)
    depth = 1 - d.clip(0, 1) ** 2
    rim = np.exp(-(((v / width - rng.choice([-1, 1]) * 0.6) / 0.3) ** 2))
    brightness = depth * rng.uniform(-85, -20) + rim * rng.uniform(20, 100)
    altered = moved + inside[..., None] * (shift + brightness[..., None])
    return np.uint8(altered.clip(0, 255)), np.float32(inside)


def candidate(field):
    _, labels = cv.connectedComponents(np.uint8(field > 0))
    counts = np.bincount(labels.ravel(), weights=field.clip(0).ravel())
    counts[0] = 0
    idx = int(counts.argmax())
    return float(counts[idx]), (labels == idx) & (idx != 0)


class SurfaceSplit:
    def __init__(self, detector, radius, net):
        self.detector = detector
        self.radius = radius
        self.net = net

    @classmethod
    def learn(cls, train, val, seed):
        detector = learn_landmarks(train, seed, refine=True)
        radius = float(detector.radius) * max(train.shape[1:3]) / 96
        data = np.concatenate(
            [crops(im, detector.locate(im)[0][:-1], radius) for im in train]
        )
        net = ReliefNet.learn(data, seed, steps=1400, damage=split, clean_every=3)
        obj = cls(detector, radius, net)
        scores = np.array([max(p[0] for p in obj.parts(im)) for im in val])
        obj.limits = {
            "radius": radius,
            "count": int(detector.count),
            "max": float(scores.max()),
            "q97": float(np.quantile(scores, 0.97)),
        }
        return obj

    def parts(self, im):
        points = self.detector.locate(im)[0][:-1]
        fields = viewscores(self.net, crops(im, points, self.radius))[1]
        for point, field in zip(points, fields, strict=True):
            mass, mask = candidate(field)
            yield mass, mask, point

    def masks(self, im):
        out = {}
        for mass, mask, point in self.parts(im):
            for name in ("max", "q97"):
                if mass > self.limits[name]:
                    full = project(mask, point, self.radius, im.shape[:2])
                    out[name] = out.get(name, False) | full
        return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    root = Path(sys.argv[2])
    model = SurfaceSplit.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    data = evaluate_detector(root, model)
    with lzma.open(f"normal_parts_surface_split_{seed}.json.xz", "xt") as f:
        json.dump(data, f, allow_nan=False)
