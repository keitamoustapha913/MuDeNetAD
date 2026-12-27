"""Measure region predictions after fitting on normal examples."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .repeatable import Repeatable


def run(root, folder):
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    for seed in (42, 7):
        model = Repeatable.learn(train, val, seed)
        record = None
        if model is not None:
            areas = [int(m.mask.sum() * 16) for m in model.groups["learned"]]
            print(root.name, seed, model.quality, areas, flush=True)
            record = {
                "quality": model.quality,
                "areas": areas,
                "images": {},
                "scores": {},
            }
            for p in sorted(root.glob("test/*/*.png")):
                im = read(p)
                scores, opts = model.options(im)
                group = p.parent.name
                t = (
                    load_mask(root, group, p, im.shape[:2])
                    if group != "good"
                    else im[:, :, 0] < 0
                )
                k = group + "/" + p.stem
                record["scores"][k] = scores
                record["images"][k] = [
                    int(t.sum()),
                    {
                        key: [int((v & t).sum()), int(v.sum())]
                        for key, v in opts.items()
                    },
                ]
        with lzma.open(folder / f"{root.name}{seed}.xz", "wt") as f:
            json.dump(record, f, allow_nan=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
