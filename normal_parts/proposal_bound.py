"""Offline diagnostic only. Use annotations to bound whole-mask and pixel selectors."""

from itertools import combinations
from pathlib import Path

import numpy as np

from .substance_results import read


def counts(item):
    ids, negative, positive = np.asarray(item, dtype=np.int64)
    bits = (ids[:, None] >> np.arange(12)) & 1
    return positive.sum(), positive @ bits, (positive + negative) @ bits


def optimum(truth, hits, sizes):
    """Exact maximum pooled Dice for one choice per photo, including good photos.

    At fraction n/d, maximize 2*d*hits - n*(truth + size). Truth is
    constant, so each photo can be optimized independently. Zero total
    residual certifies optimality. Use integer arithmetic for this test.
    """
    if truth <= 0:
        raise ValueError("Need positive ground truth")
    n, d = 0, 1
    while True:
        choice = (2 * d * hits - n * sizes).argmax(axis=-1, keepdims=True)
        a = 2 * int(np.take_along_axis(hits, choice, axis=-1).sum())
        b = truth + int(np.take_along_axis(sizes, choice, axis=-1).sum())
        if a * d == b * n:
            return a / b
        n, d = a, b


def bounds(data):
    rows = [
        v for k, v in data.items() if k.startswith(("good/", "structural_anomalies/"))
    ]
    t, h, p = map(np.asarray, zip(*(counts(v) for v in rows), strict=True))
    truth = int(t.sum())
    hist = np.zeros(4096, dtype=np.int64)
    for ids, _, positive in rows:
        np.add.at(hist, ids, positive)
    # Subset sums count true pixels missed by every fit in a group.
    for i in range(12):
        pairs = hist.reshape(-1, 2, 1 << i)
        pairs[:, 1] += pairs[:, 0]
    for group in combinations(range(12), 6):
        x, y = h[:, group], p[:, group]
        covered = truth - int(hist[4095 ^ sum(1 << i for i in group)])
        yield (
            optimum(truth, x, y),
            optimum(truth, np.c_[x, t * 0], np.c_[y, t * 0]),
            2 * covered / (truth + covered),
        )


if __name__ == "__main__":
    data = read(Path("normal_parts_twelve_votes.json.xz"))
    for name, scores in zip(
        ("whole", "or empty", "union subset"),
        np.array(list(bounds(data))).T,
        strict=True,
    ):
        print(
            name,
            "first/fresh",
            100 * scores[[0, -1]],
            "min/median/max",
            100 * np.percentile(scores, [0, 50, 100]),
            "passes",
            sum(scores > 0.85),
        )
