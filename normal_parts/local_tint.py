"""Model neighborhood color conditional on brightness for reflective surfaces."""

import argparse
import json
import lzma
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.ndimage import distance_transform_edt

from .data import load_normals
from .fine_surface_check import evaluate_detector


def codes(image):
    b, g, r = cv.split(image.astype("f"))

    def smooth(x):
        return cv.blur(x, (9, 9))

    light = np.int32(smooth(g) / 8)
    red = np.clip(np.int32(np.rint(2 * smooth(r - g))) + 32, 0, 63)
    blue = np.clip(np.int32(np.rint(smooth(b - g))) + 32, 0, 63)
    return (light * 64 + red) * 64 + blue


def fields(image, table):
    distance = table[codes(image)]
    return [cv.blur(distance, (n, n)) for n in (5, 11, 19)]


@dataclass
class LocalTint:
    table: np.ndarray
    limits: dict

    @classmethod
    def learn(cls, train, val):
        count = np.zeros(32 * 64 * 64, np.int64)
        for im in train:
            count += np.bincount(codes(im).ravel(), minlength=count.size)
        table = (
            distance_transform_edt(count.reshape(32, 64, 64) < len(train))
            .astype("f")
            .ravel()
        )
        scores = np.array([[f.max() for f in fields(im, table)] for im in val])
        return cls(table, {"peak": scores.max(0).tolist()})

    def masks(self, image):
        out = {}
        maps = fields(image, self.table)
        for i, (score, threshold) in enumerate(
            zip(maps, self.limits["peak"], strict=True)
        ):
            if threshold <= 0 or score.max() <= threshold:
                continue
            for factor in (0.25, 0.5, 0.75):
                _, labels = cv.connectedComponents(np.uint8(score > factor * threshold))
                mask = np.isin(labels, np.unique(labels[score > threshold]))
                out[f"{i}_{factor}"] = mask
                out[f"{i}_{factor}_local"] = mask & (
                    maps[0] > self.limits["peak"][0] / 4
                )
        return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model = LocalTint.learn(
        *(load_normals(args.root / group / "good") for group in ("train", "validation"))
    )
    record = evaluate_detector(args.root, model)
    with lzma.open(args.output, "xt") as stream:
        json.dump(record, stream, allow_nan=False)
