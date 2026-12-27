"""Refit normal variants and evaluate material substitutions."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read, register
from .material_profile import MaterialProfile, proposals
from .mode_tracks import Tracks
from .track_residual import Residual


def evaluate(model, root, val):
    cal = []
    for im in val:
        sim, stats, _ = proposals(model, im)
        cal.append([sim, stats])
    rows = {}
    for p in sorted(root.glob("test/*/*.png")):
        im = read(p)
        sim, stats, opts = proposals(model, im)
        group = p.parent.name
        t = (
            load_mask(root, group, p, im.shape[:2])
            if group != "good"
            else np.zeros(im.shape[:2], bool)
        )
        rows[group + "/" + p.stem] = [
            int(t.sum()),
            sim,
            stats,
            {k: [int((v & t).sum()), int(v.sum())] for k, v in opts.items()},
        ]
    return {"cal": cal, "images": rows, "area": int(model.residual.band.cover.sum())}


def run(root, folder):
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    aligned, template, _ = register(train)
    for seed in (42, 7):
        tracks = Tracks(aligned, template, val, seed, controls=False)
        if not tracks.parts:
            raise ValueError("No moving parts")
        model = MaterialProfile.fit(Residual(tracks, aligned, val, seed), aligned, seed)
        if model is None:
            raise ValueError("No variant profile")
        data = evaluate(model, root, val)
        with lzma.open(folder / f"{root.name}{seed}.xz", "wt") as f:
            json.dump(data, f, allow_nan=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
