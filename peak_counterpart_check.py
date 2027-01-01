"""Check whether unusual position peaks lack intact counterparts."""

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
from peak_counterpart import responses
from peak_discriminator import peaks, prepare, proposals
from tile_expectation import colors
from tile_reliability_check import empty


def check(root, images, control):
    bank, mean, scale = prepare(root)

    def measure(image):
        observed = colors(tiles(image)[None]).numpy()[0]
        field, y, x = peaks(observed, mean, scale)
        return field, y, x, responses(observed, bank, field, y, x)

    return evaluate(root, images, control, measure)


def evaluate(root, images, control, measure):
    valid = [measure(read(p)) for p in sorted((root / "validation/good").glob("*.png"))]
    grow = float(np.quantile(np.stack([v[0] for v in valid]), 0.995))
    limits = {k: max(float(v[-1][k].max()) for v in valid) for k in valid[0][-1]}
    if limits["position"] != control["limits"]["position"]:
        raise ValueError("Different position limit")
    rows = {}
    for product, key in sorted(images):
        if product != root.name:
            continue
        path = root / "test" / (key + ".png")
        image = read(path)
        field, y, x, values = measure(image)
        # Counterpart checks can veto existing position peaks, never introduce one.
        masks = {
            k: render(
                proposals(
                    field,
                    y,
                    x,
                    np.where(v > limits[k], values["position"], 0),
                    limits["position"],
                    grow,
                ),
                image.shape[:2],
            )
            for k, v in values.items()
        }
        truth = (
            load_mask(root, path.parent.name, path, image.shape[:2])
            if path.parent.name != "good"
            else np.zeros(image.shape[:2], bool)
        )
        rows[key] = {k: list(count(m, truth)) for k, m in masks.items() if m.any()}
        if rows[key].get("position") != control["rows"][key].get("position"):
            raise ValueError("Different position proposal: " + key)
    return [root.name, {"limits": limits, "rows": rows}]


def run(checker):
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    controls = dict(
        map(json.loads, Path("peak_discriminator_results.txt").read_text().splitlines())
    )
    images = empty()
    for root in map(Path, sys.argv[1:]):
        print(
            json.dumps(checker(root, images, controls[root.name]), allow_nan=False),
            flush=True,
        )


if __name__ == "__main__":
    run(check)
