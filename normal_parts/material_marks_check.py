"""Measure simulated pairs and audit all real proposals."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .logical_scan_check import count
from .material_marks import Marks
from .role_vacancy_check import GROUPS


def controls(model, valid):
    centers = np.argwhere(
        cv.erode(
            model.area.astype("B"),
            np.ones((71, 71), "B"),
            borderType=cv.BORDER_CONSTANT,
            borderValue=0,
        )
    )
    if not len(centers):
        return None
    results = {}
    for kind in ("aligned", "perpendicular"):
        rng = np.random.default_rng(285)
        scores = []
        for im in valid:
            center = centers[rng.integers(len(centers))][::-1]
            a = rng.uniform(0, np.pi)
            d = np.array([np.cos(a), np.sin(a)])
            truth = np.zeros(model.area.shape, "B")
            for k in (-1, 1):
                p = center + k * 20 * d
                delta = 8 * (
                    d if k < 0 or kind == "aligned" else np.array([-d[1], d[0]])
                )
                cv.line(
                    truth,
                    tuple(np.rint(p - delta).astype(int)),
                    tuple(np.rint(p + delta).astype(int)),
                    1,
                    4,
                )
            alpha = cv.GaussianBlur(truth.astype("f"), (7, 7), 1.25)[:, :, None]
            edited = np.rint((1 - alpha) * im + alpha * rng.uniform(50, 90)).astype("B")
            mask = model.propose(edited)
            scores.append(
                0
                if mask is None
                else float(200 * (truth & mask).sum() / (truth.sum() + mask.sum()))
            )
        results[kind] = [
            len(scores),
            int(np.count_nonzero(scores)),
            float(np.mean(scores)),
        ]
    return results


def measure(root, seed, train, valid):
    model = Marks.fit(train, valid, seed)
    if model is None:
        return None
    proposals = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            mask = model.propose(im)
            if mask is None:
                continue
            truth = (
                np.zeros_like(mask)
                if group == "good"
                else load_mask(root, group, path, mask.shape)
            )
            proposals[group + "/" + path.stem] = count(mask, truth)
    return {
        "channels": [model.hi, model.lo],
        "limit": model.limit,
        "controls": controls(model, valid),
        "proposals": proposals,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    results = {42: {}, 7: {}}
    for root in args.roots:
        train, valid = [
            load_normals(root / g / "good") for g in ("train", "validation")
        ]
        for seed, record in results.items():
            record[root.name] = measure(root, seed, train, valid)
    print(json.dumps(results, allow_nan=False))
