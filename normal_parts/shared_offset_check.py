"""Test shared landmark correction and transfer to an excluded product."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .area_landmarks import learn_landmarks
from .data import load_normals
from .landmark_band import ComponentPositions
from .landmark_offset import LandmarkOffset
from .role_camera_check import references, translate
from .shared_offset import GRID, ShiftNet, crop, training


def evaluate(images, components, ref, ridge, seed):
    rng = np.random.default_rng(seed)
    patches, labels, local = [], [], []
    for im in images:
        rows = components.locate(im)
        if rows is None:
            continue
        shifted = rows.copy()
        shifted[:, :2] += rng.normal(0, components.radius * 3 / 16, (len(rows), 2))
        refined = ridge.refine(im, shifted)
        patches.extend(crop(im, p[:2], p[2]) for p in shifted)
        labels.extend((rows[:, :2] - shifted[:, :2]) * 8 / components.radius)
        local.extend((refined[:, :2] - shifted[:, :2]) * 8 / components.radius)
    return (
        ref.fields(patches),
        torch.tensor(np.stack(labels)).float(),
        torch.tensor(np.stack(local)).float(),
    )


def camera(images, components, ref, ridge):
    """Compare motion of the same predictions before and after a camera shift."""
    rng = np.random.default_rng(553)
    views = [[], []]
    local = [[], []]
    residual = []
    for im in images:
        shift = rng.choice([-3, 3], 2)
        moved = translate(im, shift)
        p, q = [components.detector.locate(a)[0][:-1] for a in (im, moved)]
        idx = references(q[None], p[None], shift[None])[0] - shift
        residual.extend((q - idx - shift) * 8 / components.radius)
        for j, (a, b) in enumerate(((im, idx), (moved, q))):
            rows = np.column_stack([b, np.full(len(b), components.radius)])
            views[j].extend(crop(a, c, components.radius) for c in b)
            local[j].extend((ridge.refine(a, rows)[:, :2] - b) * 8 / components.radius)
    return (
        tuple(ref.fields(x) for x in views),
        torch.tensor(np.stack(residual)).float(),
        torch.tensor(np.stack(local)).float(),
    )


def prepare(root, seed):
    train = load_normals(root / "train/good")
    detector = learn_landmarks(train, seed, refine=True)
    radius = float(getattr(detector, "radius", 3)) * max(train.shape[1:3]) / 96
    components = ComponentPositions(detector, radius)
    ref, examples = training(components, train, seed)
    ridge = LandmarkOffset.learn(components, train, seed)
    val = load_normals(root / "validation/good")
    clean = load_normals(root / "test/good")
    return {
        "radius": radius,
        "examples": examples,
        "validation": evaluate(val, components, ref, ridge, 550),
        "test": evaluate(clean, components, ref, ridge, 554),
        "camera": camera(clean, components, ref, ridge),
    }


def scale(sets):
    x = torch.cat([d[0] for d in sets])[:, 2].flatten(1)
    y = torch.cat([d[1] for d in sets])
    return min(
        (1, 2, 4, 8, 16, 32, 64, 128, 256),
        key=lambda a: float((((a * x).softmax(1) @ GRID - y) ** 2).mean()),
    )


@torch.no_grad()
def measure(data, shared, held, temp):
    def predict(x):
        z = x[:, 2].flatten(1)
        return {
            "none": torch.zeros((len(z), 2)),
            "peak": GRID[z.argmax(1)],
            "soft": (z * temp).softmax(1) @ GRID,
            "shared": shared(x),
            "held": held(x),
        }

    x, t, r = data
    if isinstance(x, tuple):
        first, second = map(predict, x)
        predictions = {k: second[k] - a for k, a in first.items()}
        predictions["ridge"] = r[1] - r[0]
        t = -t
    else:
        predictions = predict(x)
        predictions["ridge"] = r
    result = {}
    for k, y in predictions.items():
        errors = (y - t).norm(dim=1) / 8
        result[k] = [
            float(errors.mean()),
            float(errors.median()),
            float(errors.quantile(0.9)),
        ]
    return {"count": len(t), "errors": result}


def run(roots, seed):
    if len({root.name for root in roots}) != len(roots) or len(roots) < 2:
        raise ValueError("Need distinct products")
    sets = [prepare(root, seed) for root in roots]
    training_sets = [data["examples"] for data in sets]
    shared = ShiftNet.fit(training_sets, seed)
    report = {}
    for i, (root, data) in enumerate(zip(roots, sets, strict=True)):
        other = training_sets[:i] + training_sets[i + 1 :]
        held = ShiftNet.fit(other, seed)
        temp = scale(other)
        report[root.name] = {
            "radius": data["radius"],
            "queries": len(data["examples"][1]),
            "scale": temp,
            **{
                key: measure(data[key], shared, held, temp)
                for key in ("validation", "test", "camera")
            },
        }
    return report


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
