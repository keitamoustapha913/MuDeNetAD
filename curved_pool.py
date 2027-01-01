"""Average learned damage probabilities before calibrating the strongest response."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from curved_consensus import eligible
from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.site_curved import fields, fit, outline, peak
from normal_parts.site_exposure import discover, downsample
from normal_parts.site_exposure import fit as fit_modes
from normal_parts.site_interior import crops
from normal_parts.warning_cache import score


def pooled(maps):
    if len(maps) != 3:
        raise ValueError("Expected three models")
    return [*maps, np.mean(maps, axis=0)]


def responses(nets, patches):
    for group in zip(*(fields(net, patches) for net in nets), strict=True):
        yield pooled([item[1] for item in group])


class SurfacePool:
    def __init__(self, train, valid, seeds):
        if len(set(seeds)) != 3 or len(seeds) != 3:
            raise ValueError("Expected three distinct seeds")
        self.support = discover(fit_modes(downsample(train), seeds[0]), train)
        if self.support is None:
            return
        a = [crop for im in train for _, crop in crops(im, self.support)]
        b = [crop for im in valid for _, crop in crops(im, self.support)]
        if not a or not b:
            self.support = None
            return
        self.nets = [fit(a, s) for s in seeds]
        self.limits = np.max(
            [[peak(m) for m in group] for group in responses(self.nets, a + b)], axis=0
        )

    def options(self, image):
        masks = np.zeros((4, *image.shape[:2]), bool)
        ratios = np.zeros(4)
        if self.support is not None:
            parts = list(crops(image, self.support))
            r = self.support.scale
            groups = responses(self.nets, [crop for _, crop in parts])
            for ((x, y), _), group in zip(parts, groups, strict=True):
                for i, m in enumerate(group):
                    ratios[i] = max(ratios[i], float(peak(m)) / float(self.limits[i]))
                    if peak(m) > self.limits[i]:
                        masks[i, y - r : y + r, x - r : x + r] |= (
                            cv.resize(outline(m).astype("f"), (2 * r, 2 * r)) > 0.5
                        )
        return [*masks, (masks[:3].sum(0) >= 2)], ratios

    def predict(self, image, prior):
        return prior if prior.any() else self.options(image)[0][3]


def check(root, seeds):
    model = SurfacePool(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seeds
    )
    keys = eligible(root.name)
    if model.support is None:
        return [root.name, seeds, len(keys), None]
    rows = {}
    for key in keys:
        path = root / "test" / (key + ".png")
        image = read(path)
        masks, ratios = model.options(image)
        truth = (
            load_mask(root, path.parent.name, path, image.shape[:2])
            if path.parent.name != "good"
            else np.zeros(image.shape[:2], bool)
        )
        rows[key] = [ratios.tolist(), [score(mask, truth) for mask in masks]]
    healthy = [r for k, (r, _) in rows.items() if k.startswith("good/")]
    return [
        root.name,
        seeds,
        len(keys),
        [
            model.limits.tolist(),
            np.max(healthy, axis=0).tolist(),
            {
                k: v
                for k, v in rows.items()
                if not k.startswith("good/") or max(v[0]) > 1
            },
        ],
    ]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[4:]):
        print(
            json.dumps(check(root, tuple(map(int, sys.argv[1:4]))), allow_nan=False),
            flush=True,
        )
