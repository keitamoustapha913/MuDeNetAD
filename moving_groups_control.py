"""Known-answer test for tracking two patches whose positions change independently."""

import json

import numpy as np
import torch

from masked_pool import MaskedPool
from moving_groups import Appearance


def samples(n, seed):
    rng = np.random.default_rng(seed)
    roles = np.zeros((n, 16, 24), dtype=np.int64)
    for plane in roles:
        for role in (1, 2):
            while True:
                y, x = rng.integers([13, 21])
                patch = plane[y : y + 4, x : x + 4]
                if not patch.any():
                    patch[:] = role
                    break
    colors = np.float32([[0.4, 0.4, 0.4], [0.85, 0.2, 0.3], [0.2, 0.3, 0.85]])
    data = colors[roles] + rng.normal(0, 0.035, roles.shape + (3,)).astype("f")
    return data, roles


def evaluate(labels, truth, test, target):
    # Assign arbitrary group names only for scoring, using training overlap.
    pairs = []
    for role in (1, 2):
        ids = np.arange(8)
        overlap = np.bincount(labels[truth == role], minlength=8)
        area = np.bincount(labels.ravel(), minlength=8)
        best = int(ids[np.argmax(2 * overlap / (area + (truth == role).sum()))])
        predicted = test == best
        actual = target == role
        dice = (
            200
            * (actual & predicted).sum((1, 2))
            / (actual.sum((1, 2)) + predicted.sum((1, 2)))
        )
        pairs.append(
            {"id": best, "mean": float(dice.mean()), "hits": int((dice > 0).sum())}
        )
    return pairs


def check():
    train, truth = samples(240, 100)
    test, target = samples(80, 123)
    rows = {}
    for seed in [42, 7]:
        net = Appearance.fit(train, seed)
        masks = net.assign(train)
        template = masks.mean(0).argmax(-1)
        fixed = MaskedPool.fit(train, seed).groups()
        rows[seed] = {
            "moving": evaluate(
                masks.argmax(-1), truth, net.assign(test).argmax(-1), target
            )
        }
        for name, labels in [("fixed", template), ("masked", fixed)]:
            rows[seed][name] = evaluate(
                np.broadcast_to(labels, truth.shape),
                truth,
                np.broadcast_to(labels, target.shape),
                target,
            )
    return rows


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(check(), allow_nan=False))
