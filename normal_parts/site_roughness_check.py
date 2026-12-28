"""Measure responses to rough patches added to normal test images."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import site_exposure
from .data import load_normals
from .site_interior import centers
from .site_roughness import Roughness


def challenge(model, images, fraction, smooth=False):
    rng = np.random.default_rng(83)
    noise = np.random.default_rng(84)
    scores = []
    r = model.support.scale
    for image in images:
        points = centers(image, model.support)
        if not points:
            continue
        p = points[rng.integers(len(points))]
        angle = rng.uniform(0, 2 * np.pi)
        offset = r * rng.uniform(0, 0.55) * np.array([np.sin(angle), np.cos(angle)])
        xy = tuple(np.rint(p + offset).astype(int))
        mask = np.zeros(image.shape[:2], "B")
        cv.circle(mask, xy, round(fraction * r), 1, -1)
        truth = mask > 0
        changed = image.copy()
        perturbation = noise.normal(0, 20, (truth.sum(), 1))
        if smooth:
            field = np.zeros(truth.shape, dtype="f")
            field[truth] = perturbation[:, 0]
            filtered = cv.GaussianBlur(field, (7, 7), 1.0)[truth]
            perturbation = (filtered * (20 / max(filtered.std(), 1e-6)))[:, None]
        changed[truth] = (image[truth] + perturbation).clip(0, 255)
        scores.append(
            [
                2 * (truth & m).sum() / (truth.sum() + m.sum())
                for m in model.options(changed, np.zeros_like(truth))
            ]
        )
    return np.array(scores).reshape(-1, len(model.names))


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    train, val, test = [
        load_normals(root / g / "good") for g in ("train", "validation", "test")
    ]
    for seed in (42, 7):
        model = Roughness.learn(site_exposure.learn(train, val, seed), train, val, seed)
        if model is not None:
            print(seed, model.names, model.rmse)
            for size in (0.125, 0.25):
                scores = challenge(model, test, size)
                print(
                    size,
                    len(scores),
                    (scores > 0).sum(0),
                    scores.mean(0) if len(scores) else None,
                )
