"""Resample complete normal photos to check transferred position calibration."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .role_sharpness import calibrate, position
from .set_completion import hide_one
from .shared_completion import LayoutMemory
from .shared_completion_check import locate
from .soft_layout import OccupancyNet, evidence, examples


def resample(loss, repeats=1000):
    """Keep the deletions from one photo together in every bootstrap replicate."""
    if loss.ndim != 2 or not loss.numel() or not torch.isfinite(loss).all():
        raise ValueError("Expected finite per-photo losses for each gain")
    rng = np.random.default_rng(42)
    n = loss.shape[1]
    ids = rng.integers(n, size=(repeats, n))
    winners = loss[:, ids].mean(2).argmin(0)
    gains, counts = torch.unique(2**winners, return_counts=True)
    return dict(zip(gains.tolist(), counts.tolist(), strict=True))


@torch.no_grad()
def study(net, memory, validation, good):
    def queries(layouts):
        v, y = hide_one(layouts)
        data = evidence(memory, v)
        return (
            net.logits(data.features).squeeze(-1),
            data.predictions,
            torch.as_tensor(y),
        )

    logits, points, target = queries(validation)
    gain = calibrate(logits, points, target)
    errors = torch.stack(
        [(position(logits, points, 2**i) - target).square().sum(1) for i in range(8)]
    )
    counts = resample(errors.reshape(8, len(validation), -1).mean(2))
    test, candidates, hidden = queries(good)
    metrics = {}
    for name, g in (("held", 1), ("calibrated", gain)):
        distance = (position(test, candidates, g) - hidden).norm(dim=1)
        metrics[name] = {
            "rmse": distance.square().mean().sqrt().item(),
            "median": distance.quantile(0.5).item(),
            "p95": distance.quantile(0.95).item(),
            "over_100": int((distance > 100).sum()),
        }
    return {"gain": gain, "bootstrap": counts, "count": len(hidden), "errors": metrics}


def run(roots, seed, cache=None):
    if len(roots) < 2 or len({p.name for p in roots}) != len(roots):
        raise ValueError("Need distinct products")
    rows = [locate(root, seed) for root in roots] if cache is None else cache
    training = [examples(row["train"][:, :-1, :2]) for row in rows]
    results = {}
    for i, (root, row) in enumerate(zip(roots, rows, strict=True)):
        net = OccupancyNet.fit(training[:i] + training[i + 1 :], seed)
        memory = LayoutMemory.learn(row["train"][:, :-1, :2])
        results[root.name] = study(
            net, memory, row["val"][:, :-1, :2], row["good"][:, :-1, :2]
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(run(args.roots, args.seed), allow_nan=False, indent=2))
