"""Generate independent material predictions for pairing with the original runs."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import read
from .extent_dense import teachers
from .extent_mass import mass, material
from .extent_mass_results import read as archive

PARTNERS = {"42": "13", "7": "31"}


def collect(root):
    sizes = archive("extent_dense")[root.name]["sizes"]
    images = [read(p) for p in sorted(root.glob("train/good/*.png"))]
    train, pairs = zip(
        *[(im, p) for im in images if (p := teachers(im, sizes)) is not None],
        strict=True,
    )
    valid = [read(p) for p in sorted(root.glob("validation/good/*.png"))]
    test = {
        p.parent.name + "/" + p.stem: read(p) for p in sorted(root.glob("test/*/*.png"))
    }
    data = {}
    for s in PARTNERS.values():
        model = material(train, np.stack(pairs), int(s))
        data[s] = {
            "validation": [mass(model, im) for im in valid],
            "test": {k: mass(model, im) for k, im in test.items()},
        }
        print(s, np.percentile(data[s]["validation"], [0, 50, 100]), flush=True)
    return data


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    result = collect(Path(sys.argv[1]))
    with lzma.open("normal_parts_material_repeat.xz", "wt") as f:
        json.dump(result, f, allow_nan=False)
