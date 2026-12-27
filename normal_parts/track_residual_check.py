"""Evaluate tracked appearance and spatial variant predictions after normal fitting."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .data import load_normals, read, register
from .mode_tracks import Tracks
from .mode_tracks_results import read as archive
from .track_residual import Residual


def run(root, folder):
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    aligned, template, _ = register(train)
    control = archive(Path("normal_parts_mode_islands.xz"))
    for seed in (42, 7):
        model = Tracks(aligned, template, val, seed, controls=False)
        if list(model.box) != control[str(seed)][root.name]["box"]:
            raise ValueError("Different interior patch")
        model = Residual(model, aligned, val, seed)
        record = {"parts": [p.limits.tolist() for p in model.parts], "images": {}}
        print(seed, record["parts"], flush=True)
        for path in sorted(root.glob("test/*/*.png")):
            im = read(path)
            stats, opts = model.options(im)
            group = path.parent.name
            t = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else im[:, :, 0] < 0
            )
            k = group + "/" + path.stem
            record["images"][k] = [
                int(t.sum()),
                stats,
                {key: [int((v & t).sum()), int(v.sum())] for key, v in opts.items()},
            ]
        with lzma.open(folder / f"{seed}.xz", "wt") as f:
            json.dump({root.name: record}, f, allow_nan=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
