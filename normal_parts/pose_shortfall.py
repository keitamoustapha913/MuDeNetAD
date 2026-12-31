"""Estimate the search area for an absent mobile part from normal poses."""

import argparse
import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import pose_inventory as pose
from .data import read
from .length_continuity import prepare_sample
from .logical_scan_check import count
from .role_vacancy_check import GROUPS

SEEDS = (42, 7)


def support(train, sizes, span, shape):
    """Fit the occupied region from the usual number of highest-ranked axes."""
    usual = int(np.bincount([len(row) for row in train]).argmax())
    if not usual:
        raise ValueError("No recurring pose")
    points = np.float32(
        [
            o + axis * sizes[k] * end
            for row in train
            for k, _, o, axis, _ in row[:usual]
            for end in (0, 1)
        ]
    )
    hull = cv.convexHull(points)
    box = cv.boxPoints(cv.minAreaRect(hull))

    def expand(vertices):
        mask = cv.fillConvexPoly(np.zeros(shape, "B"), np.rint(vertices).astype("i"), 1)
        return cv.distanceTransform(1 - mask, cv.DIST_L2, 5) <= span

    return expand(hull), expand(box)


def outlines(image, zones):
    hull, box = zones
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    threshold = cv.threshold(gray[box], 0, 255, cv.THRESH_OTSU)[0]
    bright = gray > threshold
    majority = bright[box].mean() > 0.5
    return hull, box, box & (bright == majority)


def fit_counts(training, validation, sizes, span, shape):
    result = {}
    for s in SEEDS:
        train = [row[s] for row in training]
        held = [row[s] for row in validation]
        if not train or not held:
            raise ValueError("Need healthy training and validation observations")
        limit = min(map(len, train + held))
        if not limit:
            return None
        result[s] = (limit, support(train, sizes, span, shape))
    return result


def infer(observations, reference, image, previous, seed):
    if previous.any() or reference is None:
        return previous
    if any(len(observations[s]) >= reference[s][0] for s in SEEDS):
        return previous
    return outlines(image, reference[seed][1])[-1]


def learn(root):
    valid = (read(p) for p in sorted(root.glob("validation/good/*.png")))
    images = [read(p) for p in sorted(root.glob("train/good/*.png"))[::3]]
    return learn_prepared(prepare_sample(images, paired=False), valid)


def fit_images(train, valid):
    return learn_prepared(prepare_sample(list(train[::3]), paired=False), valid)


@dataclass
class Observer:
    inventory: tuple[int, ...]
    observe: Callable

    def __call__(self, image):
        return self.observe(image)


def learn_prepared(data, valid):
    if data is None:
        return None
    images, rows, sizes, sets, reference, span = data
    inventory = Counter(map(tuple, sets)).most_common(1)[0][0]
    templates = pose.templates_for(reference, sizes)
    region = pose.envelope(rows, sizes)

    def view(image):
        return pose.observe(image, sizes, templates, region)

    views = [view(im) for im in images]
    samples = pose.examples(rows, views, sizes, inventory=inventory)
    if samples is None:
        return None
    models = {s: pose.fit(*samples, s) for s in SEEDS}

    def detect(v):
        return {
            s: pose.detect(v, model, sizes, span, limit=len(inventory) + 1)
            for s, model in models.items()
        }

    def observe(image):
        return detect(view(image))

    training = [detect(v) for v in views]
    validation = [observe(image) for image in valid]
    fitted = fit_counts(training, validation, sizes, span, images[0].shape[:2])
    if fitted is None:
        return None
    return Observer(inventory, observe), fitted, training, validation


def inspector(root, seed):
    return predictor(learn(root), seed)


def predictor(trained, seed):
    def predict(image, previous):
        if trained is None or previous.any():
            return previous
        observe, fitted, _, _ = trained
        return infer(observe(image), fitted, image, previous, seed)

    return predict


def record(root, trained):
    if trained is None:
        return None
    observe, fitted, training, validation = trained

    def counts(row):
        return [len(row[s]) for s in SEEDS]

    output = {
        "training": list(map(counts, training)),
        "validation": list(map(counts, validation)),
        "test": {},
    }
    if len(observe.inventory) > 2:
        output["count_limit"] = len(observe.inventory) + 1
    for g in GROUPS:
        for path in sorted((root / "test" / g).glob("*.png")):
            image = read(path)
            row = observe(image)
            candidates = {}
            for s in SEEDS:
                limit, zones = fitted[s]
                if len(row[s]) < limit:
                    shape = image.shape[:2]
                    truth = (
                        np.zeros(shape, bool)
                        if g == "good"
                        else load_mask(root, g, path, shape)
                    )
                    candidates[str(s)] = [
                        count(mask, truth) for mask in outlines(image, zones)
                    ]
            output["test"][g + "/" + path.stem] = [counts(row), candidates]
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    roots = parser.parse_args().roots
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    print(
        json.dumps(
            {r.name: record(r, learn(r)) for r in roots},
            separators=(",", ":"),
            allow_nan=False,
        )
    )
