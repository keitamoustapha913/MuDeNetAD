"""Fit one network across products and evaluate every earlier empty mask."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from fine_context import render, tiles
from localization_metrics import load_mask
from normal_parts.data import read
from normal_parts.logical_scan_check import count
from peak_discriminator import (
    fit,
    patches,
    peaks,
    prepare,
    proposals,
    tensor,
    training_rows,
)
from tile_expectation import colors
from tile_reliability_check import empty


@torch.no_grad()
def measure(image, mean, scale, nets):
    observed = colors(tiles(image)[None]).numpy()[0]
    field, y, x = peaks(observed, mean, scale)
    batch = tensor(patches(observed, mean, scale, y, x))
    values = {"position": field[y, x]}
    for seed, net in nets.items():
        values[str(seed)] = field[y, x] * net(batch).flatten().sigmoid().numpy()
    values["both"] = np.minimum(values["42"], values["7"])
    return field, y, x, values


def check(root, mean, scale, nets, images, extra=None):
    valid = [
        measure(read(p), mean, scale, nets)
        for p in sorted((root / "validation/good").glob("*.png"))
    ]
    grow = float(np.quantile(np.stack([v[0] for v in valid]), 0.995))
    limits = {
        k: max(grow, max(float(v[-1][k].max()) for v in valid)) for k in valid[0][-1]
    }
    if extra is not None:
        for k, value in extra.items():
            limits[k] = max(limits[k], value)
    rows = {}
    for product, key in sorted(images):
        if product != root.name:
            continue
        path = root / "test" / (key + ".png")
        image = read(path)
        field, y, x, values = measure(image, mean, scale, nets)
        masks = {
            k: render(proposals(field, y, x, v, limits[k], grow), image.shape[:2])
            for k, v in values.items()
        }
        truth = (
            load_mask(root, path.parent.name, path, image.shape[:2])
            if path.parent.name != "good"
            else np.zeros(image.shape[:2], bool)
        )
        rows[key] = {k: count(m, truth) for k, m in masks.items() if m.any()}
    return [root.name, {"limits": limits, "rows": rows}]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    stats = {}
    examples = []
    for root in sorted(map(Path, sys.argv[1:])):
        bank, mean, scale = prepare(root)
        stats[root] = (mean, scale)
        examples.extend(training_rows(bank, np.random.default_rng(42)))
        del bank
    data = np.concatenate(examples, axis=1)
    del examples
    nets = {s: fit(data, s) for s in (42, 7)}
    images = empty()
    for root, (mean, scale) in stats.items():
        print(
            json.dumps(check(root, mean, scale, nets, images), allow_nan=False),
            flush=True,
        )
