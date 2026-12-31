"""Compare occupancy changes with identical predicted travel boundaries."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask
from normal_parts import mobile_counts as mobile
from normal_parts import mobile_spectrum as spectrum
from normal_parts.data import read
from normal_parts.warning_cache import score
from occupancy_rotation import calibrate, fit, masks, validation
from travel_forecast import Forecast
from vacant_area import examples, train


def measure(root, seed):
    def load(split):
        return np.stack(
            [
                mobile.gray_image(read(p))
                for p in sorted((root / split / "good").glob("*.png"))
            ]
        )

    images = load("train")
    spec = mobile.discover(images[:64])
    discovery = spectrum.discover(images, spec)
    rows = list(examples(images, spec, discovery))
    held = validation(load("validation"), spec, discovery)
    support = Forecast.learn(rows, seed)
    models = {"original": train(rows, seed), "rotated": fit(rows, seed)}
    levels = {k: calibrate(net, held) for k, net in models.items()}
    limit = max(float(m.mean()) for _, m in rows)
    print("Calibrated", seed, len(held), levels, file=sys.stderr, flush=True)
    results = {}
    for line in Path(f"paired_fresh_{seed}.txt").read_text().splitlines():
        p, key, _, _, _, _, area = line.split()
        if p != root.name or not int(area):
            continue
        path = root / "test" / (key + ".png")
        image = read(path)
        if int(area) <= limit * np.prod(image.shape[:2]):
            continue
        options = masks(image, support.maps(image)["reachable"], models, levels)
        truth = (
            load_mask(root, path.parent.name, path, image.shape[:2])
            if path.parent.name != "good"
            else np.zeros(image.shape[:2], bool)
        )
        results[key] = {k: score(pred, truth) for k, pred in options.items()}
    baseline = dict(
        map(json.loads, Path("travel_forecast_results.txt").read_text().splitlines())
    )[root.name][str(seed)]
    if {k: v["original"] for k, v in results.items()} != {
        k: v["reachable"] for k, v in baseline[-1].items()
    }:
        raise ValueError("Different baseline predictions")
    return [root.name, seed, len(rows), len(held), levels, results]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(measure(Path(sys.argv[1]), int(sys.argv[2])), allow_nan=False))
