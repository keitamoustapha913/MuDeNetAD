"""Measure standalone view conflicts on held normal and logical images."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .area_landmarks import learn_landmarks
from .context_views import ContextViews, collect, features
from .data import load_normals, read
from .discovery import feature_modes
from .landmark_pair import ViewNet
from .landmark_targets import correspondence
from .view_scale import StableView


def evaluate(images, points, radius, seed):
    centers = correspondence(points[0]).mean(0)
    (x, z), (val, a), (good, b), (logical, c) = [
        collect(ims, p, centers, radius) for ims, p in zip(images, points, strict=True)
    ]
    y = feature_modes(z, seed)
    modes = np.stack([z[y == j].mean(0) for j in np.unique(y)])
    model = ContextViews(centers, radius, modes, {}, [])
    if len(modes) < 2 or len(np.unique(model.classes(a))) != len(modes):
        return {}

    def color(patches):
        return patches.reshape(*patches.shape[:2], -1).astype("f")

    results = {}
    for name, extract in (
        ("color", color),
        ("centered_gray", features),
        ("stable", features),
    ):
        data = extract(np.concatenate([x, val, good, logical]))
        train, validation, test, query = np.split(
            data, np.cumsum([len(x), len(val), len(good)])
        )
        records = []
        clean = np.zeros(len(good), bool)
        alarms = np.zeros(len(logical), bool)
        with torch.random.fork_rng(devices=[]):
            for j in range(len(centers)):
                net = ViewNet.fit(train[:, j], y, seed)
                selected = {}
                if name == "stable" and np.array_equal(
                    net.classify(validation[:, j]), model.classes(a)
                ):
                    net = StableView.fit(
                        train[:, j], y, validation[:, j], model.classes(a), seed
                    )
                    selected = {"size": net.size, "scores": net.scores}
                accepted = net.classify(validation[:, j]) == model.classes(a)
                false = net.classify(test[:, j]) != model.classes(b)
                conflict = net.classify(query[:, j]) != model.classes(c)
                if accepted.all():
                    clean |= false
                    alarms |= conflict
                records.append(
                    {
                        **selected,
                        "center": centers[j].tolist(),
                        "validation_errors": int((~accepted).sum()),
                        "test_errors": int(false.sum()),
                        "logical_conflicts": int(conflict.sum()),
                    }
                )
        results[name] = {
            "roles": records,
            "clean": np.flatnonzero(clean).tolist(),
            "logical": np.flatnonzero(alarms).tolist(),
            "images": [len(good), len(logical)],
        }
    return results


def check(root, seed):
    images = [
        load_normals(root / split / "good") for split in ("train", "validation", "test")
    ]
    images.append(
        np.stack(
            [read(p) for p in sorted((root / "test/logical_anomalies").glob("*.png"))]
        )
    )
    model = learn_landmarks(images[0], seed, refine=True)
    points = [
        np.stack([model.locate(im)[0][: model.count] for im in group])
        for group in images
    ]
    return evaluate(
        images,
        points,
        round(getattr(model, "radius", 3) * max(images[0].shape[1:3]) / 96),
        seed,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    print(
        json.dumps(
            {
                root.name: {str(s): check(root, s) for s in (42, 7)}
                for root in args.roots
            },
            allow_nan=False,
        )
    )
