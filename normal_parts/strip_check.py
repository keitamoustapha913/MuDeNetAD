"""Measure local texture and synthetic practice on the same aligned components."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .axis_witness import learn as align
from .data import load_normals
from .motif_progress import choices, incoming, read
from .strip_control import control
from .strip_memory import extract, fields, fit_density, valid
from .strip_practice import learn, predict, signals
from .surplus_views import project
from .warning_cache import score, verified_masks


def calibration(axis, net, group):
    values = [signals(predict(net, n, c)) for n, c in group if valid(axis, n)]
    return {k: max(r[k][0] for r in values) for k in ("mass", "peak")}


def practice(axis, net, tr, va, test):
    limits = {
        group: calibration(axis, net, examples)
        for group, examples in (("train", tr), ("val", va))
    }
    images = {}
    for k, ((n, c, g), prior, t) in test.items():
        if not valid(axis, n):
            continue
        proposals = {}
        for kind, (value, j, a) in signals(predict(net, n, c)).items():
            mask = project(g[j, :48, :208], np.uint8(a), prior.shape)
            proposals[kind] = [value, score(mask, t), score(mask & prior, t)]
        images[k] = proposals
    return {"limits": limits, "images": images}


def density(axis, model, va, test):
    def peak(fs):
        return [
            float(max(cv.blur(f, (w, h)).max() for f in fs))
            for w, h in [(1, 1), (9, 7), (17, 11), (31, 15)]
        ]

    limits = np.max(
        [peak(fields(axis, model, n, c)) for n, c in va if valid(axis, n)], axis=0
    )
    return {
        "period": model[0],
        "limits": limits.tolist(),
        "peaks": {
            k: peak(fields(axis, model, n, c))
            for k, ((n, c, g), m, t) in test.items()
            if valid(axis, n)
        },
    }


def run(root, cache, seed, starts):
    train, val = (load_normals(root / g / "good") for g in ("train", "validation"))
    axis, locate, _, _ = align(train, val, seed)
    tr, va = (
        [(extract(axis, im, locate(im)))[:2] for im in group] for group in (train, val)
    )
    old = choices(
        incoming(Path("."))[str(seed)],
        read(Path("normal_parts_motif_gap.json.xz"))[str(seed)],
    )[0]
    test = {
        k: (extract(axis, im, locate(im)), m, t)
        for k, im, m, t in verified_masks(root, cache, seed, {"images": old})
    }
    result = {
        "density": density(axis, fit_density(axis, tr, seed), va, test),
        "practice": {},
    }
    for start in starts:
        net = learn(axis, tr, start)
        result["practice"][str(start)] = practice(axis, net, tr, va, test)
        if start == seed:
            result["control"] = control(axis, net, va)
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    data = run(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        int(sys.argv[3]),
        list(map(int, sys.argv[5:])),
    )
    with lzma.open(Path(sys.argv[4]), "xt") as f:
        json.dump(data, f, allow_nan=False)
