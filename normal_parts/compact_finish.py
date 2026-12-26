"""Use the normal finish of repeated parts to resolve ambiguous extra objects."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.spatial.distance import cdist

from .data import load_normals
from .patch_balance_results import read
from .patch_search import PatchSearch
from .warning_cache import score, verified_masks


def appearance(image, center, radius):
    side = 2 * radius + 1
    tile = cv.getRectSubPix(image, (side, side), tuple(np.asarray(center, "f"))).astype(
        "f"
    )
    y, x = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    light = tile.mean(2)
    inside = x * x + y * y <= radius**2
    bright = inside & (light >= np.median(light[inside]))
    b, g, r = tile[bright].T
    detail = np.abs(light - cv.GaussianBlur(light, (5, 5), 1))
    return np.float32(
        [
            (b - g).mean(),
            (r - g).mean(),
            (b - r).std(),
            light[bright].mean(),
            light[bright].std(),
            detail[bright].mean(),
        ]
    )


class CompactFinish:
    def __init__(self, search, radius, bank):
        self.search = search
        self.radius = radius
        self.scale = np.maximum(bank.std(0), 0.25)
        self.bank = bank / self.scale

    def scores(self, samples):
        z = samples / self.scale
        return np.stack(
            [cdist(z[:, :n], self.bank[:, :n]).min(1) for n in (2, 3, 6)], 1
        )

    @classmethod
    def learn(cls, train, val):
        search = PatchSearch.learn(train)
        if search is None:
            return None
        radius = round(search.outer * max(train.shape[1:3]) / 192)

        def collect(images):
            return np.stack(
                [
                    appearance(im, row[:2], radius)
                    for im in images
                    for row in search.locate(im)[:-1]
                ]
            )

        model = cls(search, radius, collect(train))
        model.limits = model.scores(collect(val)).max(0)
        return model

    def masks(self, image, prior):
        n, labels, stats, centers = cv.connectedComponentsWithStats(np.uint8(prior))
        if n < 3:
            return {}
        area = stats[:, 4]
        candidates = np.flatnonzero(area[1:] >= 0.1 * area[1:].max()) + 1
        if len(candidates) < 2:
            return {}
        peaks = self.search.locate(image)
        # Compare isolated candidate regions whose centers match the learned motif.
        distances = cdist(centers[candidates], peaks[:, :2]).min(1)
        extent = stats[candidates, 2:4].max(1)
        keep = (distances <= self.radius / 2) & (extent <= 3 * self.radius)
        indices = candidates[keep]
        if not len(indices):
            return {}
        scores = self.scores(
            np.stack([appearance(image, centers[i], self.radius) for i in indices])
        )
        out = {}
        for j, mode in enumerate(("tint", "spread", "surface")):
            novel = indices[scores[:, j] > self.limits[j]]
            if len(novel) == 1:
                out[mode] = labels == novel[0]
        return out


def run(root, cache):
    model = CompactFinish.learn(
        *(load_normals(root / g / "good") for g in ("train", "validation"))
    )
    if model is None:
        raise ValueError("No recurring components")
    base = read(Path("normal_parts_trim_live.json.xz"))
    results = {}
    for s, record in base.items():
        rows = results[s] = {}
        for key, image, mask, truth in verified_masks(root, cache, s, record):
            rows[key] = (
                {name: score(m, truth) for name, m in model.masks(image, mask).items()}
                if mask.any()
                else {}
            )
    return {"runs": results, "radius": model.radius, "limits": model.limits.tolist()}


if __name__ == "__main__":
    cv.setNumThreads(1)
    result = run(Path(sys.argv[1]), Path(sys.argv[2]))
    with lzma.open(sys.argv[3], "xt") as stream:
        json.dump(result, stream, allow_nan=False)
