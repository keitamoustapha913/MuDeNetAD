"""Measure single-cell substitutions with and without unrelated movement."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.spatial.distance import cdist

from .bag_flow import Inventory, signature
from .bag_repair import repair
from .data import read
from .five_product_audit import COUNTS
from .grid_context import describe


def trial(model, rng, move):
    totals = np.zeros((2, 3))
    for i, photo in enumerate(model.train):
        x = photo.copy()
        order = rng.permutation(len(photo))
        target, source = order[:2]
        x[target] = photo[source]
        displaced = order[2 : 2 + move]
        x[displaced] = photo[np.roll(displaced, 1)]
        distances = cdist(signature(x[None]), model.signatures)[0]
        distances[i] = np.inf
        for j, index in enumerate((i, distances.argmin())):
            ref = model.train[index]
            cost = cdist(x, ref, "sqeuclidean") / x.shape[1]
            assigned, gain = repair(cost, cdist(ref, ref, "sqeuclidean") / x.shape[1])
            for k, field in enumerate((cost.diagonal(), assigned, gain)):
                best = field.max()
                if best > 1e-10:
                    ties = np.isclose(field, best, rtol=1e-8, atol=1e-10)
                    totals[j, k] += ties[target] / ties.sum()
    return totals.tolist()


def check(root):
    grids = np.stack(
        [describe(read(path)) for path in sorted(root.glob("validation/good/*.png"))]
    )
    model = Inventory.fit(grids)
    return {
        "n": len(grids),
        "stationary": trial(model, np.random.default_rng(42), 0),
        "moved": trial(model, np.random.default_rng(42), 26),
    }


if __name__ == "__main__":
    cv.setNumThreads(1)
    roots = list(map(Path, sys.argv[1:]))
    if sorted(r.name for r in roots) != sorted(COUNTS):
        raise ValueError("Expected all five datasets")
    data = {}
    for root in roots:
        data[root.name] = check(root)
        print(root.name, data[root.name], flush=True)
    Path("normal_parts_bag_repair_probe.json").write_text(
        json.dumps(data, allow_nan=False)
    )
