"""Audit masked landmark regression and changes to real vacancy masks."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .layout_decoder import fit_decoder, prefer, select, upgrade
from .live_layout import fit_prepared, prepare
from .logical_scan_check import count
from .role_sharpness import experiment
from .role_vacancy_check import GROUPS
from .set_completion import hide_one
from .shared_completion import LayoutMemory
from .shared_completion_check import rmse
from .soft_layout import OccupancyNet, evidence, examples


def changes(root, old, new):
    result = {}
    if new is old:
        return result
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            a, b = old.predict(im), new.predict(im)
            if np.array_equal(a, b):
                continue
            truth = (
                np.zeros_like(a)
                if group == "good"
                else load_mask(root, group, path, a.shape)
            )
            result[group + "/" + path.stem] = [count(a, truth), count(b, truth)]
    return result


def audit(roots, seed, prepared, models):
    sets = [examples(row["train"][:, :-1, :2]) for _, row in prepared]
    report = {}
    for i, (root, (detector, row), model) in enumerate(
        zip(roots, prepared, models, strict=True)
    ):
        held = row["val"][:, :-1, :2]
        if model is None:
            memory = LayoutMemory.learn(row["train"][:, :-1, :2])
            sources = sets[:i] + sets[i + 1 :]
            previous = experiment(
                sources, seed, OccupancyNet.fit(sources, seed), memory, held
            )[0]
        else:
            memory, previous = model.memory, model.predict_center
        decoder, gains = select(memory, previous, held, seed)
        use = prefer(gains) and model is not None
        new = (
            upgrade(model, load_normals(root / "validation/good"), seed)
            if use
            else model
        )
        good = np.stack(
            [
                detector.locate(read(p))[0][:-1]
                for p in sorted((root / "test/good").glob("*.png"))
            ]
        )
        x, y = hide_one(good)
        broken = LayoutMemory.learn(row["train"][:, :-1, :2], shuffle=seed)
        report[root.name] = {
            "wins": int((gains > 0).sum()),
            "validation": len(gains),
            "enabled": use,
            "deletions": len(y),
            "previous": rmse(y, previous(x)["calibrated"]),
            "decoder": rmse(y, decoder(x)),
            "changes": changes(root, model, new),
            "shuffled": rmse(y, fit_decoder(broken, seed)(x)),
            "linear_mass": rmse(y, evidence(memory, x).hard()),
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    prepared = [prepare(root, args.seed) for root in args.roots]
    models = fit_prepared(args.roots, prepared, args.seed)
    print(json.dumps(audit(args.roots, args.seed, prepared, models), allow_nan=False))
