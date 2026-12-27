"""Fit normal appearance modes and compare predictions from separate regions."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, pose, read, register, translate
from .mode_islands import Islands


def exchange(model, val):
    aligned = [translate(im, pose(im, model.template)) for im in val]
    labels = np.array([model.aligned_measure(im)[0] for im in aligned])
    x, y, w, h = model.box
    region = np.s_[y : y + h, x : x + w]
    counts = {}
    for same in (True, False):
        conflicts = 0
        total = 0
        for i, im in enumerate(aligned):
            pool = np.flatnonzero(
                ((labels == labels[i]) == same) & (np.arange(len(labels)) != i)
            )
            if not len(pool):
                continue
            z = im.copy()
            z[region] = aligned[pool[i % len(pool)]][region]
            a, b, *_ = model.aligned_measure(z)
            conflicts += int(a != b)
            total += 1
        counts["same" if same else "different"] = [conflicts, total]
    return counts


def run(root, folder):
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    from functools import lru_cache

    @lru_cache(maxsize=1)
    def alignment():
        return register(train)[:2]

    for seed in (42, 7):
        model = Islands.learn(train, val, seed, lambda _: (*alignment(), None))
        record = None
        print(root.name, seed, model is not None, flush=True)
        if model is not None:
            print(model.box, model.limit, model.support.sum(), flush=True)
            record = {
                "exchange": exchange(model, val),
                "box": model.box,
                "limits": model.limit.tolist(),
                "images": {},
            }
            for p in sorted(root.glob("test/*/*.png")):
                im = read(p)
                opts = model.options(im)
                group = p.parent.name
                t = (
                    load_mask(root, group, p, im.shape[:2])
                    if group != "good"
                    else im[:, :, 0] < 0
                )
                record["images"][group + "/" + p.stem] = [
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
