"""Measure standalone mobile inventory discovery before any other inspector."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_mobile_templates import Search, Space, discover, split, train
from .shared_pigment_report import recount
from .shared_texture_consistency_report import add


def gray(path):
    return cv.cvtColor(read(path, 320), cv.COLOR_BGR2GRAY)


def variants(search, seed, x, p, train_end, valid_end):
    k = search.count
    cutoff = (
        np.quantile(p[:train_end, k - 1, 2], 0.2)
        + np.quantile(p[:train_end, k, 2], 0.8)
    ) / 2
    raw = p[:, :, 2] > cutoff
    yield "template", raw, np.zeros_like(raw), None
    for shuffle in (False, True):
        net = train(x[:train_end], k, seed, shuffle=shuffle)
        logits = net(x)
        active = (logits[..., 0].numpy() > 0) & (p[:, :, 2] >= 0)
        types = logits[..., 1].numpy() > 0
        expected = split(logits[:train_end], k)
        if expected != split(logits[train_end:valid_end], k):
            expected = None
        if not shuffle:
            yield "total", active, types, None
        yield "shuffled" if shuffle else "typed", active, types, expected


def audit(search, seed, images, n, m, paths):
    p, x = search.observe(images)
    area = search.area(images[0].shape, p[:n])
    space = Space.learn(search, images[:n], p[:n])
    stop = n + m
    masks = {}
    for name, active, types, expected in variants(search, seed, x, p, n, stop):
        correct = active.sum(1) == search.count
        if expected is not None:
            correct &= (active & types).sum(1) == expected
        yield f"{seed} {name} counts {search.count} {expected} {correct[:n].sum()}/{n} {correct[n:stop].sum()}/{m}"
        if correct[n:stop].mean() < 0.9:
            continue
        masks[name] = [
            search.outline(area, p[i], active[i], types[i], expected)
            for i in range(stop, len(images))
        ]
        if name == "typed":
            masks["boundary"] = [
                search.outline(space.region, p[i], active[i], types[i], expected)
                for i in range(stop, len(images))
            ]
            masks["available"] = [
                search.outline(
                    space.available(images[i], p[i, active[i]]),
                    p[i],
                    active[i],
                    types[i],
                    expected,
                )
                for i in range(stop, len(images))
            ]
    rows = {}
    for i, path in enumerate(paths):
        shape = read(path).shape[:2]
        label = path.parent.name
        truth = (
            np.zeros(shape, bool)
            if label == "good"
            else load_mask(path.parents[2], label, path, shape)
        )
        add(
            rows,
            label,
            truth,
            {
                k: cv.resize(
                    v[i].astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST
                )
                > 0
                for k, v in masks.items()
            },
        )
    for name in masks:
        yield f"{seed} {name} test {recount(rows[name])}"


def run(root, seeds):
    paths = sorted(root.glob("train/good/*.png"))
    images = [gray(p) for p in paths[:40]]
    proposal = discover(images)
    if proposal is None:
        yield f"{root.name} inactive"
        return
    search = Search(*proposal)
    valid = sorted(root.glob("validation/good/*.png"))
    test = sorted(root.glob("test/*/*.png"))
    images.extend(gray(p) for p in paths[40:] + valid + test)
    for seed in seeds:
        for line in audit(search, seed, images, len(paths), len(valid), test):
            yield f"{root.name} {line}"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        for line in run(root, (42, 7)):
            print(line, flush=True)
