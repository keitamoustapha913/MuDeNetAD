"""Locate a shared surface response before thresholding individual outlines."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import blemish
from .data import load_normals, read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS
from .surface_indent import damage
from .surface_indent_results import PARTNERS


def window(mask):
    x, y, w, h = cv.boundingRect(np.uint8(mask))
    return np.s_[max(0, y - 20) : y + h + 20, max(0, x - 20) : x + w + 20]


def responses(models, mask, im):
    sl = window(mask)
    a, b = [blemish.field(net, mask, im)[sl].copy() for net in models.values()]
    return a, b, blemish.texture(im)[sl].copy()


def fields(response):
    a, b, detail = response
    mean = (a + b) * 0.5
    return mean, mean + 0.3 * detail, np.minimum(a, b) + 0.3 * detail


def scales(z):
    return [cv.blur(z, (w, w)) for w in (5, 15, 31)]


def calibrate(normals):
    # Estimate local first and second moments in a neighborhood, with a
    # floor for the variance where the normal background is very uniform.
    moments = []
    for group in zip(*(fields(r) for r in normals), strict=True):
        z = np.stack(group)
        mu = cv.blur(z.mean(0), (31, 31))
        var = cv.blur(np.square(z).mean(0), (31, 31)) - mu**2
        moments.append((mu, np.sqrt(np.maximum(var, 1))))
    limits = blemish.limits_from([scores(r, moments)[0] for r in normals])
    return moments, limits


def scores(response, moments):
    maps = []
    for field, (mu, std) in zip(fields(response), moments, strict=True):
        maps.extend([scales(field), scales((field - mu) / std)])
    return np.array([blemish.peaks(s) for s in maps]), maps


def predict(response, calibration, *, centered=False):
    moments, limits = calibration
    peaks, maps = scores(response, moments)
    excess = (peaks - limits) / np.maximum(1, abs(limits))
    outputs = []
    for j, row in enumerate(excess):
        if row.max() <= 0:
            outputs.append(None)
            continue
        pos = maps[j][1 if centered else row.argmax()].argmax()
        # Separate the evidence used to locate the defect from its extent.
        outline = maps[j - j % 2][1]
        outputs.append([blemish.outline(outline, pos, t) for t in (0, -1.5)])
    return peaks, outputs


def localize(response, calibration, mask, prior, ordinary):
    """Apply the selected method to an unseen image without annotations.

    prior is the mask before the surface stage. ordinary is the full-frame
    tight texture-assisted prediction from the ordinary corruption model.
    """
    if prior.any():
        return prior
    _, outputs = predict(response, calibration)
    pair = outputs[2]
    if pair is None or not pair[0].any():
        return ordinary
    result = np.zeros_like(mask, bool)
    result[window(mask)] = pair[0]
    return result


def evaluate(root, mask, normal, test, *, centered=False):
    calibration = calibrate(normal)
    record = {"limits": calibration[1].tolist(), "images": {}}
    sl = window(mask)
    for key, response in test:
        peaks, outputs = predict(response, calibration, centered=centered)
        if not any(outputs):
            continue
        group, stem = key.split("/")
        path = root / "test" / group / (stem + ".png")
        truth = (
            np.zeros_like(mask, bool)
            if group == "good"
            else load_mask(root, group, path, mask.shape)
        )
        options = [
            None if pair is None else [count(m, truth[sl])[1:] for m in pair]
            for pair in outputs
        ]
        record["images"][key] = [int(truth.sum()), peaks.tolist(), options]
    return record


def collect(root, seed, *, centered=False):
    train = load_normals(root / "train/good")
    mask = blemish.region(train)
    if mask is None:
        return None
    models = {
        s: blemish.learn(train, mask, s, damage=damage) for s in (seed, PARTNERS[seed])
    }
    del train
    normal = [
        responses(models, mask, read(path))
        for path in sorted(root.glob("validation/good/*.png"))
    ]
    test = (
        (group + "/" + path.stem, responses(models, mask, read(path)))
        for group in GROUPS
        for path in sorted((root / "test" / group).glob("*.png"))
    )
    return evaluate(root, mask, normal, test, centered=centered)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--seed", type=int, required=True, choices=PARTNERS)
    parser.add_argument("--centered", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {
                root.name: collect(root, args.seed, centered=args.centered)
                for root in args.roots
            },
            allow_nan=False,
        )
    )
