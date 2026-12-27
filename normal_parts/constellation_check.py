"""Fit normal slot hypotheses and save overlap counts for eligible collections."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .constellation import Constellation
from .data import load_normals, read


def run(root, folder):
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    for seed in (42, 7):
        model = Constellation.learn(train, val, seed)
        print(root.name, seed, model is not None, flush=True)
        record = None
        if model is not None:
            record = {"centers": model.centers.tolist(), "cut": model.cut, "images": {}}
            for path in sorted(root.glob("test/*/*.png")):
                im = read(path)
                masks = model.options(im)
                group = path.parent.name
                t = (
                    load_mask(root, group, path, im.shape[:2])
                    if group != "good"
                    else im[:, :, 0] < 0
                )
                record["images"][group + "/" + path.stem] = [
                    int(t.sum()),
                    {k: [int((m & t).sum()), int(m.sum())] for k, m in masks.items()},
                ]
        with lzma.open(folder / f"{root.name}{seed}.xz", "wt") as f:
            json.dump(record, f, allow_nan=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
