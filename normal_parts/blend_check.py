"""Refit the learned material hierarchy and measure candidate masks."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .blend import Blend
from .data import load_normals, read
from .intruder import Intruder
from .repeatable import Repeatable


def run(root, folder, seed):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    base = Repeatable.learn(train, val, seed)
    if base is None:
        return
    detector = Blend(Intruder(base, train, val, seed), train, val, seed)
    images = {}
    for p in sorted(root.glob("test/*/*.png")):
        im = read(p)
        opts = detector.options(im)
        group = p.parent.name
        t = (
            load_mask(root, group, p, im.shape[:2])
            if group != "good"
            else im[:, :, 0] < 0
        )
        images[group + "/" + p.stem] = [
            int(t.sum()),
            {k: [int((v & t).sum()), int(v.sum())] for k, v in opts.items()},
        ]
    folder.mkdir(exist_ok=True, parents=True)
    with lzma.open(folder / f"{root.name}{seed}.xz", "wt") as f:
        json.dump(images, f, allow_nan=False)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    run(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
