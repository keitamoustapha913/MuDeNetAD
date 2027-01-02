"""Audit conservation on remixed healthy grids and original benchmark masks."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_atlas import patches
from .shared_conserved import Inventory, remix
from .shared_pigment_report import recount
from .shared_predictive_groups import SIDE
from .shared_predictive_groups_report import auc
from .shared_texture_consistency_report import add


def compare(x, y, z, seed):
    mixed = remix(y, 1234, 4)
    for control in ("random", "remixed", "trained"):
        model = Inventory.fit(x, seed, control)
        for adjust in (False, True):
            clean = model.explain(y, adjust)[0]
            broken = model.explain(mixed, adjust)[0]
            wins = (broken[:, None] > clean).float() + 0.5 * (
                broken[:, None] == clean
            ).float()
            if control == "trained" and not adjust:
                scores, masks = model.predict(y, z, quantile=0.95)
                yield (
                    "trained_p95",
                    float(100 * wins.mean()),
                    scores.numpy(),
                    masks.numpy(),
                )
            scores, masks = model.predict(y, z, adjust)
            yield (
                control + ("_adjusted" if adjust else ""),
                float(100 * wins.mean()),
                scores.numpy(),
                masks.numpy(),
            )


def batch(paths):
    return torch.from_numpy(np.stack([patches(read(p), SIDE) for p in paths]))


def report(root, seed, x, y, z):
    paths = sorted(root.glob("test/*/*.png"))
    labels = np.array([p.parent.name for p in paths])
    results = list(compare(x, y, z, seed))
    rows = {}
    for i, path in enumerate(paths):
        shape = read(path).shape[:2]
        label = path.parent.name
        truth = (
            np.zeros(shape, bool)
            if label == "good"
            else load_mask(root, label, path, shape)
        )
        add(
            rows,
            label,
            truth,
            {
                k: cv.resize(
                    v[i].reshape(SIDE, SIDE).astype("B"),
                    shape[::-1],
                    interpolation=cv.INTER_NEAREST,
                )
                > 0
                for k, _, _, v in results
            },
        )
    for name, mix, scores, _ in results:
        logical, physical = [
            auc(scores, labels, t + "_anomalies") for t in ("logical", "structural")
        ]
        yield f"{seed} {root.name} {name} {mix:.3f} {logical:.3f} {physical:.3f} {recount(rows[name])}"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[2:]):
        x = batch(sorted(root.glob("train/good/*.png"))[:96])
        y = batch(sorted(root.glob("validation/good/*.png")))
        z = batch(sorted(root.glob("test/*/*.png")))
        for line in report(root, int(sys.argv[1]), x, y, z):
            print(line, flush=True)
