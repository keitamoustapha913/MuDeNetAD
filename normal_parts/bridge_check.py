"""Fit normal paired components before scoring any test images."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .bridge import Bridge
from .data import load_normals, read


def run(root, folder):
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    for seed in (42, 7):
        model = Bridge.learn(train, val, seed)
        record = None
        print(root.name, seed, model.report if model else None, flush=True)
        if model:
            record = {
                "report": model.report,
                "images": {},
                "validation": sum(bool(model.options(im)) for im in val),
            }
            for path in sorted(root.glob("test/*/*.png")):
                im = read(path)
                opts = model.options(im)
                group = path.parent.name
                t = (
                    load_mask(root, group, path, im.shape[:2])
                    if group != "good"
                    else im[:, :, 0] < 0
                )
                record["images"][group + "/" + path.stem] = [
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
