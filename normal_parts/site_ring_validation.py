"""Measure outline quality separately from candidate detection on healthy crops."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import site_item_rings as rings
from . import site_item_tone as tone
from .data import load_normals


def simulate(im, rng, aspect):
    angle = rng.uniform(-np.pi, np.pi)
    d = 33 * np.sqrt(rng.random())
    x, y = np.rint([47.5 + d * np.cos(angle), 47.5 + d * np.sin(angle)]).astype(int)
    r = int(rng.choice(rings.RADII))
    width = r * rng.uniform(0.5, 2.5)
    blur = r * rng.uniform(0.08, 0.38)
    offset = rng.uniform(-0.25, 0.25, 2) * r
    dy, dx = (
        np.indices(im.shape[:2])
        - np.array([y, x])[:, None, None]
        - offset[:, None, None]
    )
    distance = np.hypot(dy * aspect, dx / aspect)
    alpha = 1 / (1 + np.exp(((distance - width) / blur).clip(-50, 50)))
    dark = (im * (1 - alpha[..., None] * rng.uniform(0.3, 0.85))).astype("B")
    return dark, distance <= width, (y, x, r)


def evaluate(nets, crops, aspect):
    rng = np.random.default_rng(113)
    scores = []
    for im in crops:
        dark, truth, point = simulate(im, rng, aspect)
        raw = rings.rings(dark, *point)
        masks = [rings.outline(dark, *point)]
        masks.extend(rings.learned_outline(net, raw, *point) for net in nets)
        scores.append(
            [
                0 if m is None else 2 * (m & truth).sum() / (m.sum() + truth.sum())
                for m in masks
            ]
        )
    return np.mean(scores, axis=0)


def run(root):
    train = load_normals(root / "train/good")
    group = tone.sets.discover(train)
    if group is None:
        return
    for cell, params, _, radius in tone.regions(train, group):
        if 2 * radius < rings.injury.SIDE:
            continue

        def extract(images, cell=cell, params=params, radius=radius):
            crops = []
            for im in images:
                pts = tone.context.centers(im, cell, params)
                if pts is None:
                    return None
                crops.extend(rings.injury.crops(im, pts, radius, spare=False))
            return crops

        bank = extract(train[::3])
        held = extract(load_normals(root / "validation/good"))
        if not bank or not held:
            continue
        sites = rings.random_sites(bank)
        nets = [rings.fit_boundary(sites, seed) for seed in (42, 7)]
        print("train, held", len(bank), len(held))
        for aspect in (1.0, np.sqrt(2)):
            print(
                "axis ratio, brightness, seed 42, seed 7",
                aspect**2,
                evaluate(nets, held, aspect),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    run(parser.parse_args().root)
