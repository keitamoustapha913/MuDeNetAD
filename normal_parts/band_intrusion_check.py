"""Refit normal variant models and measure synthetic obstruction predictions."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .band_intrusion import Intrusion
from .data import load_normals, read, register
from .material_profile import MaterialProfile
from .mode_tracks import Tracks
from .track_residual import Residual


def evaluate(model, root, val):
    cal = [model.options(im)[0] for im in val]
    images = {}
    for path in sorted(root.glob("test/*/*.png")):
        im = read(path)
        stats, opts = model.options(im)
        g = path.parent.name
        t = (
            load_mask(root, g, path, im.shape[:2])
            if g != "good"
            else np.zeros(im.shape[:2], bool)
        )
        images[g + "/" + path.stem] = [
            int(t.sum()),
            stats,
            {k: [int((v & t).sum()), int(v.sum())] for k, v in opts.items()},
        ]
    return {"cal": cal, "images": images}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root, folder, seed = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    aligned, template, _ = register(train)
    tracks = Tracks(aligned, template, val, seed, controls=False)
    if not tracks.parts:
        raise ValueError("No moving parts")
    profile = MaterialProfile.fit(Residual(tracks, aligned, val, seed), aligned, seed)
    if profile is None:
        raise ValueError("No variant profile")
    model = Intrusion.fit(profile, aligned, seed)
    if model is None:
        raise ValueError("Material boundary too small for training crops")
    with lzma.open(folder / f"{root.name}{seed}.xz", "wt") as f:
        json.dump(evaluate(model, root, val), f, allow_nan=False)
