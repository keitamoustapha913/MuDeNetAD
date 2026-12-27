"""Refit shared mask networks and evaluate the frozen patch selection."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import fissure, mould
from .data import load_normals, read
from .mould_results import ARCHIVE
from .mould_results import read as archive

PAIRS = {"42": (42, 7), "7": (13, 31)}
SETTINGS = {"weighted": (False, 3.0), "overlap": (True, 3.0), "equal": (True, 1.0)}


def evaluate(root, ref, nets, base):
    val = fissure.validation(ref, load_normals(root / "validation/good"))
    curve = fissure.calibration(nets, val)
    images = {}
    for k, (truth, values, _) in base["images"].items():
        j = mould.select(np.asarray(values), np.asarray(base["cut"]), margin=0.25)
        if j is None:
            continue
        path = root / "test" / (k + ".png")
        im = read(path)
        pts, f = mould.candidates(ref, mould.gray(im))
        if not np.allclose(f[tuple(pts.T)], np.asarray(values)[:, 0]):
            raise ValueError("Different patch locations")
        p = fissure.field(nets, ref, im)
        masks = [fissure.outline(p, pts[j], t) for t in (0.5, fissure.cutoff(curve))]
        g = path.parent.name
        t = (
            load_mask(root, g, path, im.shape[:2])
            if g != "good"
            else np.zeros(im.shape[:2], bool)
        )
        if t.sum() != truth:
            raise ValueError("Different reference area")
        images[k] = [int(truth), [[int((m & t).sum()), int(m.sum())] for m in masks]]
    return {"curve": curve, "images": images}


def save(folder, roots, refs, nets, seed, kind):
    base = archive(ARCHIVE)[seed]
    record = {r.name: evaluate(r, refs[r], nets, base[r.name]) for r in roots}
    folder.mkdir(exist_ok=True, parents=True)
    with lzma.open(folder / f"{seed}_{kind}.xz", "wt") as f:
        json.dump(record, f, allow_nan=False)


def run(roots, folder, seed, kind):
    refs = {}
    rows = []
    for root in sorted(roots, key=lambda r: r.name):
        train = load_normals(root / "train/good")
        refs[root] = mould.reference(train)
        rows.append(mould.examples(refs[root], train))
    data = np.concatenate(rows)
    variants = ("overlap", "equal") if kind == "mixed" else (kind,)
    nets = []
    for variant in variants:
        overlap, weight = SETTINGS[variant]
        nets.extend(
            fissure.fit(data, s, overlap=overlap, weight=weight) for s in PAIRS[seed]
        )
    save(folder, roots, refs, nets, seed, kind)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    run(list(map(Path, sys.argv[4:])), Path(sys.argv[1]), sys.argv[2], sys.argv[3])
