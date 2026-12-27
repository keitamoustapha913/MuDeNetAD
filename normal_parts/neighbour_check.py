"""Inspect held-out good pairs and all test photographs after changing direction."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .mobile_extent import MobileExtent, locate
from .neighbour import overrun, propose, unsupported_spare

SCALES = {"small": 0.5, "full": 1.0, "large": 1.5}


def options(m, im):
    row = locate(m.detector, im)
    opts = {
        name: mask
        for name, s in SCALES.items()
        if (mask := propose(m, im, row, s)) is not None
    }
    extra = overrun(m, im, row)
    if extra is not None:
        opts["overrun"] = extra
    backward = propose(m, im, row, forward=False)
    if backward is not None:
        opts["backward"] = backward
    spare = unsupported_spare(m, im, row)
    if spare is not None:
        opts["spare"] = spare
    return opts


def evaluate(m, root):
    val = [options(m, read(p)) for p in sorted(root.glob("validation/good/*.png"))]
    images = {}
    for path in sorted(root.glob("test/*/*.png")):
        im = read(path)
        opts = options(m, im)
        g = path.parent.name
        t = load_mask(root, g, path, im.shape[:2]) if g != "good" else im[:, :, 0] < 0
        images[g + "/" + path.stem] = [
            int(t.sum()),
            {k: [int((v & t).sum()), int(v.sum())] for k, v in opts.items()},
        ]
    return {
        "images": images,
        "validation": {
            k: sum(k in o for o in val)
            for k in (*SCALES, "overrun", "spare", "backward")
        },
        "evidence": m.length.evidence,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    root, folder, seed = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    m = MobileExtent.learn(train, val, seed)
    if m is None:
        raise ValueError("Missing paired landmarks")
    folder.mkdir(exist_ok=True, parents=True)
    with lzma.open(folder / f"{root.name}{seed}.xz", "wt") as f:
        json.dump(evaluate(m, root), f, allow_nan=False)
