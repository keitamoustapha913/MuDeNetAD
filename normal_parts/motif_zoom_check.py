"""Refit motif segmentation and record pixel counts for the full mobile collection."""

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
from .motif_zoom import outlines, scan, train_zoom
from .patch_search import PatchSearch


def evaluate(template, net, val, root):
    cal = [scan(cv.cvtColor(im, cv.COLOR_BGR2GRAY), template)[0] for im in val]
    images = {}
    for p in sorted(root.glob("test/*/*.png")):
        gray = cv.cvtColor(read(p), cv.COLOR_BGR2GRAY)
        match = scan(gray, template)
        masks = outlines(gray, template, net, match)
        group = p.parent.name
        truth = (
            load_mask(root, group, p, gray.shape)
            if group != "good"
            else np.zeros(gray.shape, bool)
        )
        counts = {k: [int((v & truth).sum()), int(v.sum())] for k, v in masks.items()}
        images[group + "/" + p.stem] = [int(truth.sum()), *match[:2], counts]
    return {"cal": cal, "side": len(template), "images": images}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root, folder, seed = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    search = PatchSearch.learn(train)
    if search is None:
        raise ValueError("Missing mobile inventory")
    template, _ = motif_template(train, search)
    net = train_zoom(train, template, seed)
    data = evaluate(template, net, val, root)
    folder.mkdir(exist_ok=True, parents=True)
    with lzma.open(folder / f"{root.name}{seed}.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
