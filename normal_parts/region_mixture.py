"""Check whether all recurring subtypes of a learned material are present."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import material_regions as regions
from . import site_material_mixture as mixture
from .area_landmarks import thumbnail
from .data import read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS

METHODS = ("uniform", "weighted", "outline")


def hue_pair(image):
    angle = cv.cvtColor(image, cv.COLOR_BGR2HSV)[:, :, 0] * np.float32(np.pi / 180)
    return np.stack([np.cos(angle), np.sin(angle)], -1)


def inspect(images, labels, fields, seed):
    colors = {
        g: np.stack([hue_pair(im) for im in batch]) for g, batch in images.items()
    }
    alerts = {}
    floors = []
    for j in range(1, labels.max() + 1):
        m = labels == j
        model = mixture.fit(colors["train"][:, m], seed)
        limits = []
        for method in range(2):

            def shares(g, m=m, j=j, model=model, method=method):
                w = fields[g][:, m, j]
                return mixture.fractions(
                    model, colors[g][:, m], w if method else np.ones_like(w)
                )

            threshold = mixture.limits(shares("train"), shares("val"))
            limits.append(threshold.tolist())
            for g in GROUPS:
                for i in np.flatnonzero((shares(g) < threshold).any(1)):
                    alerts.setdefault((g, i), [[], []])[method].append(j)
        floors.append(limits)
    return floors, alerts


def masks(labels, field, roles, shape):
    _, weighted = roles
    fixed = [
        cv.resize(
            np.isin(labels, ids).astype("B"),
            shape[::-1],
            interpolation=cv.INTER_NEAREST,
        )
        > 0
        for ids in roles
    ]
    parts = [(labels == j, j) for j in weighted]
    return [*fixed, mixture.outline(field, parts, shape)]


def collect(root, seed, images=None):
    def load(g):
        if images is not None:
            return images[g]
        folder = root / {"train": "train/good", "val": "validation/good"}.get(
            g, "test/" + g
        )
        return np.stack([thumbnail(read(p)) for p in sorted(folder.glob("*.png"))])

    train = load("train")
    features = np.stack([regions.features(im) for im in train])
    labels = regions.discover(features)
    if labels is None:
        return None
    predict = regions.fit(features, labels, seed)
    data = {"train": train, **{g: load(g) for g in ("val", *GROUPS)}}
    fields = {g: predict(batch) for g, batch in data.items()}
    floors, alerts = inspect(data, labels, fields, seed)
    records = {}
    for g in GROUPS:
        paths = sorted((root / "test" / g).glob("*.png"))
        if len(paths) != len(data[g]):
            raise ValueError("Image count mismatch")
        for i, path in enumerate(paths):
            if (g, i) not in alerts:
                continue
            shape = read(path).shape[:2]
            roles = alerts[g, i]
            options = masks(labels, fields[g][i], roles, shape)
            truth = (
                np.zeros(shape, bool)
                if g == "good"
                else load_mask(root, g, path, shape)
            )
            records[g + "/" + path.stem] = [
                int(truth.sum()),
                roles,
                [count(m, truth)[1:] for m in options],
            ]
    return {
        "areas": np.bincount(labels.ravel()).tolist(),
        "limits": floors,
        "images": records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps({p.name: collect(p, args.seed) for p in args.roots}, allow_nan=False)
    )
