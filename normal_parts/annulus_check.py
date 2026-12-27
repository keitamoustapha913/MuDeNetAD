"""Compare disjoint and overlapping scales on the same normal locations."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .annulus import bands, options, outline, training_rows
from .data import read
from .rind import fit
from .rupture_check import PAIRS, save


def run(root, folder, nested):
    images = [read(p) for p in sorted(root.glob("train/good/*.png"))[::4]]
    rows, sub = training_rows(images, nested)
    nets = {(s, c): fit(rows, seeds, c) for s, seeds in PAIRS.items() for c in (10, 20)}
    records = {k: {"cal": [], "images": {}} for k in nets}
    for split in ("validation", "test"):
        pattern = "validation/good/*.png" if split == "validation" else "test/*/*.png"
        for p in sorted(root.glob(pattern)):
            im = read(p)
            a = bands(im, sub, nested)
            predictions = {}
            for k, net in nets.items():
                opts = options(net, a, sub)
                values = [v for v, _ in opts] or [0.0] * 3
                if split == "validation":
                    records[k]["cal"].append(values)
                    continue
                pred = (
                    [outline(im, region) for _, region in opts]
                    if values[2] > max(v[2] for v in records[k]["cal"])
                    else []
                )
                predictions[k] = (values, pred)
            if split == "validation":
                continue
            group = p.parent.name
            t = (
                load_mask(root, group, p, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            for k, (values, pred) in predictions.items():
                records[k]["images"][group + "/" + p.stem] = [
                    int(t.sum()),
                    values,
                    [[int((m & t).sum()), int(m.sum())] for m in pred],
                ]
    for (s, c), record in records.items():
        save(folder, root.name, s, str(c) + str(int(nested)), record)
        print(
            root.name,
            s,
            c,
            nested,
            len(record["cal"]),
            len(record["images"]),
            flush=True,
        )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[3:]):
        run(root, Path(sys.argv[1]), bool(int(sys.argv[2])))
