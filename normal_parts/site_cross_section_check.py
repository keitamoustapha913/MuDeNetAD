"""Measure fine color loss on previously healthy connections."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .site_cross_patch import Cross
from .site_cross_section import Section, follow, usable
from .site_visible_link import VisibleLink


def challenge(model, images, amount):
    rng = np.random.default_rng(59)
    labels = []
    scores = []
    for image in images:
        row = follow(image, model.bridge)
        if row is None or not usable(row[2]):
            continue
        left, path, obs = row
        w = obs.shape[1]
        middle = rng.integers(2 * w, len(path) - 2 * w)
        offset = rng.integers(-(w // 6), w // 6 + 1)
        ix = np.arange(middle - w, middle + w)
        rows = np.rint(path[ix]).astype(int)[:, None] + offset + np.arange(-1, 2)
        mask = np.zeros(model.bridge.orient(image).shape[:2], bool)
        mask[rows.clip(0, len(mask) - 1), (left + ix)[:, None]] = True
        if model.bridge.axis:
            mask = mask.T
        changed = image.copy()
        values = image[mask].astype("f")
        changed[mask] = np.rint(
            (1 - amount) * values + amount * values.mean(1, keepdims=True)
        )
        results = model.options(changed, np.zeros_like(mask))
        labels.append(model.group(obs))
        scores.append([2 * (m & mask).sum() / (m.sum() + mask.sum()) for m in results])
    return np.array(labels), np.array(scores).reshape(-1, len(model.names))


def check(root, seed):
    train, val, test = [
        load_normals(root / g / "good") for g in ("train", "validation", "test")
    ]
    visible = VisibleLink.learn(Cross.learn(train, val, seed), train, val, seed)
    model = Section.learn(visible, train, val, seed)
    if model is None:
        return
    print(seed, model.centers, model.names)
    for amount in (0.5, 0.75):
        group, scores = challenge(model, test, amount)
        for i in np.unique(group):
            a = scores[group == i]
            print(amount, i, len(a), (a > 0).sum(0), a.mean(0))


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    for seed in (42, 7):
        check(root, seed)
