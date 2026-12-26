"""Learn faint intrusions by reducing contrast on objects mined from good images."""

import argparse
import json
import lzma
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .discontinuity import SurfaceNet
from .fine_surface_check import evaluate_detector
from .textured_insert import Insert


def examples(train):
    sample = np.stack([cv.cvtColor(im[::5, ::5], cv.COLOR_BGR2GRAY) for im in train])
    level = cv.threshold(sample.reshape(-1, 1), 0, 1, cv.THRESH_OTSU)[0]
    bank = []
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7))
    for im in train:
        light = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        mask = cv.morphologyEx(np.uint8(light > level), cv.MORPH_CLOSE, kernel)
        _, labels, stats, centers = cv.connectedComponentsWithStats(mask)
        for j in np.flatnonzero((stats[:, 4] > 100) & (stats[:, 4] < 2500)):
            if not j:
                continue
            u, v, w, h, _ = stats[j]
            if min(u, v) <= 1 or u + w >= im.shape[1] - 1 or v + h >= im.shape[0] - 1:
                continue
            cropped = im[v : v + h, u : u + w]
            bank.append(
                (
                    cropped,
                    (labels[v : v + h, u : u + w] == j).astype("f"),
                    centers[j] - [u, v],
                )
            )
    return bank


def copy_object(crop, bank, rng):
    im, mask, center = bank[rng.integers(len(bank))]
    n = len(crop)
    mat = cv.getRotationMatrix2D(
        tuple(center), rng.uniform(0, 360), rng.uniform(0.65, 1.8)
    )
    mat[:, 2] += rng.uniform(0.25, 0.75, 2) * n - center
    obj = cv.warpAffine(im, mat, (n, n))
    support = cv.warpAffine(mask, mat, (n, n))
    mean = np.median(im[mask > 0], axis=0)
    bg = np.median(crop, axis=(0, 1))
    deviation = obj.astype("f") - mean
    surface = (
        bg
        + rng.uniform(-35, 60)
        + deviation * rng.uniform(0.18, 0.95)
        + rng.normal(0, 6, 3)
    )
    alpha = cv.GaussianBlur(support, (5, 5), rng.uniform(0.3, 1)) * rng.uniform(0.5, 1)
    return np.uint8(
        np.clip(crop + alpha[..., None] * (surface - crop), 0, 255)
    ), support


class Faint(Insert):
    @classmethod
    def learn(cls, train, val, seed):
        images = [
            cv.resize(im, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)
            for im in train
        ]
        bank = examples(images)
        if not bank:
            raise ValueError("No isolated material")
        net = SurfaceNet.learn(
            np.stack(images),
            seed,
            steps=1100,
            damage=lambda crop, rng: copy_object(crop, bank, rng),
            clean_every=3,
        )
        scores = np.stack(
            [
                cls.peaks(
                    net.raw(
                        cv.resize(im, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)
                    )
                )
                for im in val
            ]
        )
        return cls(net, {"high": scores.max(0).tolist(), "examples": len(bank)})

    def masks(self, image):
        small = cv.resize(image, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)
        return {
            key: cv.resize(
                np.uint8(mask), image.shape[1::-1], interpolation=cv.INTER_NEAREST
            )
            > 0
            for key, mask in super().masks(small).items()
        }


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    model = Faint.learn(
        *(
            load_normals(args.root / group / "good")
            for group in ("train", "validation")
        ),
        args.seed,
    )
    record = evaluate_detector(args.root, model)
    with lzma.open(args.out / f"{args.seed}.json.xz", "xt") as stream:
        json.dump(record, stream, allow_nan=False)
