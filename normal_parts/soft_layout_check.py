"""Measure ambiguity-aware completion on normal deletions and real vacancies."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals
from .shared_completion import LayoutMemory
from .shared_completion_check import locate, score_predictions
from .soft_layout import OccupancyNet, evidence, examples
from .vacancy import Vacancy


def run(roots, seed, cache=None, *, experiment=None):
    if len(roots) < 2 or len({p.name for p in roots}) != len(roots):
        raise ValueError("Need distinct products")
    rows = [locate(root, seed) for root in roots] if cache is None else cache
    sets = [examples(d["train"][:, :-1, :2]) for d in rows]
    net = OccupancyNet.fit(sets, seed) if experiment is None else None
    results = {}
    for i, (root, d) in enumerate(zip(roots, rows, strict=True)):
        held = OccupancyNet.fit(sets[:i] + sets[i + 1 :], seed)
        memory = LayoutMemory.learn(d["train"][:, :-1, :2])
        train = load_normals(root / "train/good")
        val = load_normals(root / "validation/good")
        vacancy = Vacancy.learn(
            train, val, d["train"], d["val"], float(d["radius"]), seed
        )

        def predictions(x, memory=memory, held=held):
            a = evidence(memory, x)
            return {
                "linear": memory.query(x).linear,
                "mass": a.hard(),
                "typical": a.centers[a.occupancy().argmin(1)].numpy(),
                "prior": a.prior(),
                "net": net.predict(a),
                "held": held.predict(a),
            }

        report = {}
        if experiment is not None:
            predictions, report = experiment(
                sets[:i] + sets[i + 1 :], seed, held, memory, d["val"][:, :-1, :2]
            )
        results[root.name] = score_predictions(
            root, d, memory, val, vacancy, predictions, report
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(run(args.roots, args.seed), allow_nan=False, separators=(",", ":"))
    )
