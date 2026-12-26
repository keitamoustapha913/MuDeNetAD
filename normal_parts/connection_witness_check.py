"""Archive normality scores without consulting the test annotations."""

import json
import lzma
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import torch

from .connection_witness import Witness
from .data import load_normals, read
from .linked import supports
from .strand import corridor, discover


def geometry(train):
    layout = discover(train)
    delta = np.median(
        [
            np.abs(np.diff(supports(im, *layout[:2])[:, :2], axis=0)[0])
            for im in train[:: max(1, len(train) // 24)]
        ],
        axis=0,
    )
    turn = int(delta.argmax())
    widths = [
        np.median(r[2].sum(0))
        for im in train
        if (r := corridor(im, layout, turn)) is not None
    ]
    return SimpleNamespace(
        layout=layout, turn=turn, radius=round(float(np.median(widths)) * 0.4)
    )


def run(root, seed):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    strand = geometry(train)
    model = Witness.learn(train, val, strand, seed)
    return {
        "limits": model.limits,
        "images": {
            p.parent.name + "/" + p.stem: model.scores(read(p))
            for p in sorted((root / "test").glob("*/*.png"))
        },
    }


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    data = run(Path(sys.argv[1]), int(sys.argv[2]))
    with lzma.open(sys.argv[3], "wt") as f:
        json.dump(data, f, allow_nan=False)
