"""Estimate the reference at each cell from nearby evidence on other photos."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.spatial.distance import cdist

from .bag_flow import Inventory
from .bag_repair import repair
from .data import read
from .five_product_audit import COUNTS
from .grid_context import describe


def reference(bank, x, shape):
    # Compare visible neighbors only. Remove the target before choosing peers.
    error = ((bank - x) ** 2).mean(-1)
    window = np.ones((3, 3), "f")
    window[1, 1] = 0
    # OpenCV limits the number of simultaneous channels.
    context = np.concatenate(
        [
            cv.filter2D(
                group.T.reshape(*shape, len(group)),
                -1,
                window,
                borderType=cv.BORDER_CONSTANT,
            ).reshape(len(x), -1)
            for group in np.array_split(error, (len(bank) + 127) // 128)
        ],
        axis=1,
    )
    nearest = np.argpartition(context, 4, axis=1)[:, :5]
    peers = bank[nearest, np.arange(len(x))[:, None]]
    return peers.mean(1)


def scores(x, y):
    cost = cdist(x, y, "sqeuclidean") / x.shape[1]
    _, gain = repair(cost, cdist(y, y, "sqeuclidean") / x.shape[1])
    return np.stack((cost.diagonal(), gain.clip(0)))


def check(root):
    grids = np.stack(
        [describe(read(p)) for p in sorted(root.glob("validation/good/*.png"))]
    )
    bank = Inventory.fit(grids).train
    rng = np.random.default_rng(42)
    normal = []
    trials = []
    targets = []
    for i, photo in enumerate(bank):
        other = np.delete(bank, i, axis=0)
        order = rng.permutation(len(photo))
        targets.append(order[0])

        def evaluate(x, others=other):
            expected = reference(others, x, grids.shape[1:3])
            return np.concatenate([scores(x, others.mean(0)), scores(x, expected)])

        normal.append(evaluate(photo))
        x = photo.copy()
        x[order[0]] = photo[order[1]]
        stationary = evaluate(x)
        x[order[2:28]] = photo[np.roll(order[2:28], 1)]
        trials.append([stationary, evaluate(x)])
    normal = np.stack(normal)
    scale = (normal.sum(0) - normal) / (len(bank) - 1)
    output = {}
    for mode, values in [
        ("raw", np.stack(trials)),
        ("scaled", np.stack(trials) / scale[:, None].clip(0.0001)),
    ]:
        peak = values.max(-1, keepdims=True)
        ties = np.isclose(peak, values, rtol=1e-8, atol=1e-10) & (peak > 1e-10)
        share = ties / ties.sum(-1, keepdims=True).clip(1)
        output[mode] = share[np.arange(len(bank)), :, :, targets].sum(0).tolist()
    return output


if __name__ == "__main__":
    cv.setNumThreads(1)
    roots = list(map(Path, sys.argv[1:]))
    if sorted(r.name for r in roots) != sorted(COUNTS):
        raise ValueError("Expected all five datasets")
    data = {}
    for root in roots:
        data[root.name] = check(root)
        print(root.name, data[root.name], flush=True)
    Path("normal_parts_bag_mosaic.json").write_text(json.dumps(data, allow_nan=False))
