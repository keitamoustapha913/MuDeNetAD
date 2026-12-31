"""Compare the neural foreground with the normal-image rule that supplies its labels."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask
from normal_parts import mobile_counts as mobile
from normal_parts import mobile_spectrum as spectrum
from normal_parts.data import load_normals, read
from normal_parts.live_mobile import gray
from normal_parts.logical_scan_check import count
from vacant_area import Vacancy, contours, examples, interior, train


def teacher(small, spec, level):
    points = mobile.candidates(small, spec)
    bright = small if spec[1] == 1 else 255 - small
    elongated = list(spectrum.elongated(bright, level, spec[3]))
    centers = [*points, *[row[:2] for row in elongated]]
    return contours(small, level, spec[1], centers)


def measure(root):
    images = load_normals(root / "train/good")
    small = np.stack([mobile.gray_image(im) for im in images])
    spec = mobile.discover(small[:64])
    discovery = spectrum.discover(small, spec)
    level = discovery[0]
    rows = list(examples(small, spec, discovery))
    margin = spectrum.margins(small, np.stack([gray(im) for im in images]), spec)
    models = {s: Vacancy(margin, train(rows, s)) for s in (42, 7)}
    original = dict(
        map(json.loads, Path("vacant_area_results.txt").read_text().splitlines())
    )[root.name][2]
    results = {}
    for key in sorted(set().union(*original.values())):
        path = root / "test" / (key + ".png")
        image = read(path)
        raw = gray(image)
        obs = mobile.gray_image(image)
        inside = models[42].region(image) & interior(raw)
        labels = cv.resize(teacher(obs, spec, level).astype("f"), raw.shape[::-1]) > 0.5
        a, b = [m.occupied(image) for m in models.values()]
        masks = {
            "labels": labels,
            "42": a,
            "7": b,
            "agreement": a & b,
            "either": a | b,
            "bright": (obs if spec[1] == 1 else 255 - obs) > level,
        }
        masks["bright"] = cv.resize(masks["bright"].astype("f"), raw.shape[::-1]) > 0.5
        truth = load_mask(root, path.parent.name, path, raw.shape)
        measurements = {k: count(inside & ~mask, truth) for k, mask in masks.items()}
        for s, records in original.items():
            if key in records and list(measurements[s]) != records[key]["both"]:
                raise ValueError("Repeated training changed")
        results[key] = measurements
    return results


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(measure(Path(sys.argv[1])), allow_nan=False))
