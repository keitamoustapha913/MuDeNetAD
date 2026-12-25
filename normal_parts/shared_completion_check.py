"""Compare predictions of a deleted normal landmark and real missing-part masks."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .data import load_normals, read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS
from .set_completion import SetCompletion, hide_one
from .shared_completion import LayoutAttention, LayoutMemory, training
from .vacancy import Vacancy


def locate(root, seed):
    train = load_normals(root / "train/good")
    detector = learn_landmarks(train, seed, refine=True)
    rows = {"radius": float(getattr(detector, "radius", 3))}
    for key in ("train", "val", *GROUPS):
        images = (
            train
            if key == "train"
            else load_normals(
                root / ("validation/good" if key == "val" else "test/" + key)
            )
        )
        rows[key] = np.stack([np.column_stack(detector.locate(im)) for im in images])
    return rows


def rmse(a, b):
    return float(np.mean(((a - b) ** 2).sum(1)) ** 0.5)


def evaluate(root, rows, seed, shared, held):
    points = rows["train"][:, :-1, :2]
    memory = LayoutMemory.learn(points)
    broken = LayoutMemory.learn(points, shuffle=seed)
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    vacancy = Vacancy.learn(
        train, val, rows["train"], rows["val"], float(rows["radius"]), seed
    )
    slots = (
        vacancy.completion if vacancy is not None else SetCompletion.fit(points, seed)
    )
    visible, target = hide_one(rows["val"][:, :-1, :2])
    q = memory.query(visible)
    temperature = min(
        (0, 0.5, 1, 2, 5, 10, 20, 50), key=lambda t: rmse(q.kernel(t), target)
    )

    def predictions(visible):
        q = memory.query(visible)
        return {
            "center": q.centers,
            "linear": q.linear,
            "kernel": q.kernel(temperature),
            "slots": slots.predict(visible),
            "shared": shared.predict(q),
            "held": held.predict(q),
            "shuffled": held.predict(broken.query(visible)),
        }

    return score_predictions(
        root, rows, memory, val, vacancy, predictions, {"temperature": temperature}
    )


def score_predictions(root, rows, memory, val, vacancy, predictions, report):
    """Use identical normal calibration and mask projection for each estimator."""
    for key in ("val", "good"):
        visible, target = hide_one(rows[key][:, :-1, :2])
        report[key] = {
            "count": len(target),
            "errors": {k: rmse(p, target) for k, p in predictions(visible).items()},
        }
    if vacancy is None:
        return report

    def proposals(im, centers):
        for k, center in centers.items():
            role = np.linalg.norm(memory.centers - center, axis=1).argmin()
            _, mask, values = vacancy.sample_at(im, center, role)
            yield k, float(np.quantile(values, 0.95)), mask

    def predict(group):
        batch = predictions(rows[group][:, :-2, :2])
        return [{k: p[i] for k, p in batch.items()} for i in range(len(rows[group]))]

    limits = {}
    for im, centers in zip(val, predict("val"), strict=True):
        for k, score, _ in proposals(im, centers):
            limits[k] = min(limits.get(k, np.inf), score)
    images = {}
    for group in GROUPS:
        paths = sorted((root / "test" / group).glob("*.png"))
        for path, row, centers in zip(paths, rows[group], predict(group), strict=True):
            if (row[:, 2] >= vacancy.threshold).sum() != len(memory.centers) - 1:
                continue
            im = read(path)
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            masks = {}
            for k, score, mask in proposals(im, centers):
                projected = vacancy.project(truth.shape, centers[k], mask)
                masks[k] = [*count(projected, truth)[1:], score]
            images[group + "/" + path.stem] = [int(truth.sum()), masks]
    report["vacancy"] = {"limits": limits, "images": images}
    return report


def run(roots, seed, cache=None):
    if len(roots) < 2 or len({p.name for p in roots}) != len(roots):
        raise ValueError("Need distinct products")
    rows = [locate(root, seed) for root in roots] if cache is None else cache
    sets = [training(d["train"][:, :-1, :2]) for d in rows]
    shared = LayoutAttention.fit(sets, seed)
    return {
        root.name: evaluate(
            root,
            rows[i],
            seed,
            shared,
            LayoutAttention.fit(sets[:i] + sets[i + 1 :], seed),
        )
        for i, root in enumerate(roots)
    }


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
