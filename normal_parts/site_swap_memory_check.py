"""Contrast finer patch memory and coarse statistics on exactly the same masks."""

import numpy as np

from .data import read
from .grid_context import describe
from .site_swap_calibration import bounds, evaluate
from .site_swap_memory import Memory, patches


def encode(paths):
    rows = []
    for path in paths:
        im = read(path)
        rows.append((describe(im).reshape(256, -1), patches(im)))
    return [np.stack(group) for group in zip(*rows, strict=True)]


def collect(root):
    train = encode(sorted((root / "train/good").glob("*.png"))[:-72])
    val = sorted((root / "validation/good").glob("*.png"))
    test = [
        p
        for group in ("good", "logical_anomalies")
        for p in sorted((root / "test" / group).glob("*.png"))
    ]
    query = encode(val + test)
    out = []
    for ref, grids in zip(train, query, strict=True):
        model = Memory.learn(ref)
        d = np.concatenate(
            [model.distances(grids[i : i + 48]) for i in range(0, len(grids), 48)]
        )
        for scores in [d[..., 1], d[..., 1] / (d[..., 2] + 0.01)]:
            out.append((scores[: len(val)], scores[len(val) :]))
    return out


def report(study, results):
    for name, (val, test) in zip(
        ("coarse", "coarse ratio", "fine", "fine ratio"), results, strict=True
    ):
        print(
            name,
            np.round(bounds(study, test), 2),
            np.round(evaluate(study, test > val.max()), 2),
        )
