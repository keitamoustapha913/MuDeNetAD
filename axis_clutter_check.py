"""Test independent localization of a grid in the presence of bright lines."""

import itertools
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from axis_clutter import confirm, consensus, patch_consensus, refine_local
from recurring_axes import fit_axis, periodic_peaks
from recurring_glare import sample


def probe(a, b):
    expected = periodic_peaks(a.mean(0).min(2).mean(0))
    if expected is None:
        raise ValueError("No reference for comparison")
    models = {
        str(s): fit_axis(a, s, robust=True, selector=lambda scores: scores)
        for s in (42, 7)
    }
    result = {}

    def test(name, views, reference):
        profile = np.quantile(views.mean(0).min(2), 0.25, axis=0)
        choices = {"direct": consensus(profile)}
        for s, predict in models.items():
            raw = predict(views)
            choices["unmerged" + s] = consensus(raw)
            choices[s] = patch_consensus(raw)
            choices["confirmed" + s] = confirm(choices[s], profile)
        for k, axis in choices.items():
            centers = refine_local(profile, axis)
            ok = (
                centers is None
                if reference is None
                else centers is not None
                and len(centers) == len(reference)
                and np.all(abs(centers - reference) <= 2)
            )
            result.setdefault(name, {}).setdefault(k, []).append(bool(ok))

    test("blank", np.zeros_like(b), None)
    test("original", b, expected)
    for l, r in itertools.pairwise(expected):
        for width in [1, 3]:
            for fraction in [0.125, 0.25, 0.5, 1.0]:
                views = b.copy()
                mid = (int(l) + int(r)) // 2
                n = round(b.shape[1] * fraction)
                start = (b.shape[1] - n) // 2
                views[:, start : start + n, mid - width // 2 : mid + width // 2 + 1] = (
                    255
                )
                test("full" if fraction == 1 else "partial", views, expected)
                if fraction == 1:
                    test("translated", np.roll(views, 5, axis=2), expected + 5)
        for position in (1 / 3, 2 / 3):
            off = b.copy()
            point = round(l + position * (r - l))
            off[:, :, point - 1 : point + 1] = 255
            test("off_center", off, expected)
    for p in expected:
        views = b.copy()
        margin = int(np.diff(expected).min() // 6)
        start = max(0, p - margin)
        stop = min(b.shape[2], p + margin + 1)
        views[:, :, start:stop] = np.median(b, axis=2, keepdims=True)
        test("erased", views, None)
    return {
        k: {s: [sum(rows), len(rows)] for s, rows in data.items()}
        for k, data in result.items()
    }


if __name__ == "__main__":
    root = Path(sys.argv[1])
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    train, valid = [
        sample(root / g / "good").swapaxes(1, 2) for g in ("train", "validation")
    ]
    print(json.dumps(probe(train, valid)))
