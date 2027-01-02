"""Measure detail lost when recurring items are reduced to a common size."""

import sys
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import shared_relief as previous
from .shared_contact_path_report import evaluate
from .shared_experts import groups
from .shared_surface_swap import Swap, calibrate, fields, response, train, update


def views(image, items, *, reduced=False):
    """Keep location, size and predicted identity fixed across both views."""
    for role, crops in items:
        result = []
        for x, y, w, small in crops:
            crop = cv.resize(small, (w, w)) if reduced else image[y : y + w, x : x + w]
            result.append((x, y, w, crop))
        yield role, result


def window(image, donor, rng):
    """Train on local windows without changing the source pixel spacing."""
    y, x = rng.integers(np.array(image.shape[:2]) - 79)
    return previous.pit(image[y : y + 80, x : x + 80], donor, rng)


def prepare(images, parts, *, reduced=False):
    return [list(views(im, groups(im, parts), reduced=reduced)) for im in images]


def fit_window(data, seed):
    bank = {}
    for items in data:
        for role, crops in items:
            bank.setdefault(role, []).extend(c[-1] for c in crops if c[2] >= 80)
    if not any(bank.values()):
        return None
    return train(
        [im for crops in bank.values() for im in crops],
        [None] * (8 * len(data)),
        seed,
        steps=650,
        edit=window,
    )


def fit_scale(parts, net, data, n):
    """Estimate a separate healthy response at each position in each group."""
    bank = {}
    for i, items in enumerate(data):
        for role, crops in items:
            if i >= n and role not in bank:
                continue
            bank.setdefault(role, ([], []))[int(i >= n)].extend(response(net, crops))
    refs = {}
    limits = {}
    for role, (training, validation) in bank.items():
        refs[role] = calibrate(training)
        limits[role] = {}
        for z in training + validation:
            update(limits[role], fields(z, refs[role]))
    return Swap(parts, net, refs, limits)


@dataclass
class Comparison:
    native: Swap
    reduced: Swap
    local: Swap

    @classmethod
    def fit(cls, images, valid, seed):
        base = previous.learn(images, valid, seed)
        if base is None:
            return None
        parts = base.parts
        n = len(images)
        healthy = [*images, *valid]
        data = prepare(healthy, parts)
        local = fit_window(data[:n], seed)
        if local is None:
            return None
        return cls(
            fit_scale(parts, base.net, data, n),
            fit_scale(parts, base.net, prepare(healthy, parts, reduced=True), n),
            fit_scale(parts, local, data, n),
        )

    def options(self, image, prior):
        out = dict.fromkeys(("prior", "native", "reduced", "window"), prior)
        if prior.any():
            return out
        items = list(groups(image, self.native.parts))
        for name, model in [
            ("native", self.native),
            ("reduced", self.reduced),
            ("window", self.local),
        ]:
            crops = views(image, items, reduced=name == "reduced")
            out[name] = model.from_groups(crops, prior)["relative"]
        return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed, *roots = sys.argv[1:]
    evaluate(
        list(map(Path, roots)),
        int(seed),
        None,
        "shared_relief",
        previous.Inspector,
        Comparison.fit,
    )
