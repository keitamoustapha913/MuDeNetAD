import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .extent_dense import teachers
from .extent_mass import bounds, mass, material
from .extent_mass_results import evaluate
from .extent_mass_results import read as load_archive
from .logical_scan_results import summarize


def run(root, info):
    images = [read(p) for p in sorted(root.glob("train/good/*.png"))]
    region = bounds(images)
    print(root, region.sum(), flush=True)
    records = [
        (im, p) for im in images if (p := teachers(im, info["sizes"])) is not None
    ]
    train, pairs = zip(*records, strict=True)
    val = [read(p) for p in sorted(root.glob("validation/good/*.png"))]
    paths = sorted(root.glob("test/*/*.png"))
    saved = {}
    rounds = load_archive("peak_set_full")[root.name][1]
    for s in ("42", "7"):
        net = material(train, np.stack(pairs), int(s))
        valid = [mass(net, im) for im in val]
        result = info[s]
        details = {}
        for path in paths:
            key = path.parent.name + "/" + path.stem
            value = mass(net, read(path))
            truth = (
                load_mask(root, path.parent.name, path, region.shape)
                if path.parent.name != "good"
                else np.zeros_like(region)
            )
            new = [int(truth.sum()), int((truth & region).sum()), int(region.sum())]
            details[key] = [value, new]
        saved[s] = {"validation": valid, "details": details}
        print(s, np.percentile(valid, [0, 50, 100]), flush=True)
        for name, rows in evaluate(result, saved[s], rounds, s).items():
            summary = summarize(rows)
            print(
                name,
                summary["logical_anomalies"],
                summary["clean"],
                summary["combined"]["dice"],
                summary["structural_anomalies"]["dice"],
                flush=True,
            )
    return saved


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    with lzma.open("normal_parts_extent_dense.xz") as f:
        archive = json.load(f)
    roots = list(map(Path, sys.argv[1:]))
    if sorted(r.name for r in roots) != sorted(archive):
        raise ValueError("Supply all five products")
    out = {
        r.name: run(r, archive[r.name])
        for r in roots
        if len(archive[r.name]["sizes"]) == 2
    }
    with lzma.open("normal_parts_extent_mass.xz", "wt") as f:
        json.dump(out, f, allow_nan=False)
