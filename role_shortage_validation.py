"""Hide centers on complete validation photographs and score inferred role sets."""

import itertools
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from normal_parts import conserved_types as types
from normal_parts.data import read
from role_shortage import Shortage, assignment
from role_territory import ordered


def evaluate(model, held):
    roles = model.roles
    n = roles.count
    points = np.stack(
        [types.peaks(im, roles.mask, roles.radius)[:n, 1:] for im in held]
    )
    layouts = ordered(points, roles.axis)
    rows = {}
    for count in range(1, n):
        trials = []
        for hidden in itertools.combinations(range(n), count):
            mask = np.isin(np.arange(n), hidden)
            for layout in layouts:
                visible = layout[~mask]
                nearest = assignment(roles.centers, visible)
                learned = model.missing(visible)
                trials.append(
                    [
                        np.array_equal(nearest, mask),
                        np.array_equal(learned, mask),
                        learned.sum() == count,
                    ]
                )
        rows[count] = [len(trials), *np.sum(trials, axis=0).tolist()]
    return rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])

    def load(split):
        return np.stack(
            [
                types.thumbnail(read(p))
                for p in sorted((root / split / "good").glob("*.png"))
            ]
        )

    train = load("train")
    held = load("validation")
    print(
        json.dumps(
            {s: evaluate(Shortage.fit(train, held, s), held) for s in [42, 7]},
            allow_nan=False,
        )
    )
