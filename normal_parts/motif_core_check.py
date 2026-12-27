"""Refit normal motifs and audit their openings and smaller copies."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .mobile_residue import motif_template
from .motif_core import calibrate, cavity, learn, observations, options
from .motif_zoom import train_zoom
from .patch_search import PatchSearch


def evaluate(root, template, count, net, zoom, limits):
    core = cavity(template)
    images = {}
    for p in sorted(root.glob("test/*/*.png")):
        im = read(p)
        obs = observations(im, template, count, core)
        stats, opts = options(im, template, core, net, zoom, obs, limits)
        group = p.parent.name
        truth = (
            load_mask(root, group, p, im.shape[:2])
            if group != "good"
            else np.zeros(im.shape[:2], bool)
        )
        counts = {k: [int((v & truth).sum()), int(v.sum())] for k, v in opts.items()}
        images[group + "/" + p.stem] = [int(truth.sum()), stats, counts]
    return {"images": images, "limits": limits, "size": int(core.sum())}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root, folder, seed = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    search = PatchSearch.learn(train)
    if search is None:
        raise ValueError("No recurring motif")
    template, _ = motif_template(train, search)
    core = cavity(template)
    rows = [
        observations(im, template, search.count, core)
        for ims in (train, val)
        for im in ims
    ]
    limits = calibrate(core, rows)
    net = learn(np.concatenate([v[:-1] for _, v, _ in rows[: len(train)]]), core, seed)
    zoom = train_zoom(train, template, seed)
    data = evaluate(root, template, search.count, net, zoom, limits)
    folder.mkdir(exist_ok=True, parents=True)
    with lzma.open(folder / f"{root.name}{seed}.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
