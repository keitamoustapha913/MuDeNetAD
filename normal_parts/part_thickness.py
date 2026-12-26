"""Estimate normal material thickness to separate touching objects."""

import argparse
import json
import lzma
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np

from .data import load_normals
from .fine_surface_check import evaluate_detector


def chroma(image):
    b, g, r = cv.split(image)
    return cv.max(cv.max(b, g), r) - cv.min(cv.min(b, g), r)


def depth(values, threshold):
    return cv.distanceTransform(np.uint8(values > threshold), cv.DIST_L2, 5)


@dataclass
class Thickness:
    limits: dict

    @classmethod
    def learn(cls, train, val):
        # Estimate the color spread separating the main foreground from the background.
        sample = np.stack([chroma(im)[::8, ::8] for im in train])
        threshold = cv.threshold(sample.reshape(-1, 1), 0, 1, cv.THRESH_OTSU)[0]
        if threshold <= 0:
            return None
        limits = {}
        for factor in (0.25, 0.35, 0.5):
            level = threshold * factor
            scores = [
                depth(chroma(im), level).max()
                for images in (train, val)
                for im in images
            ]
            limits[str(factor)] = [level, float(max(scores))]
        return cls(limits)

    def masks(self, image):
        values = chroma(image)
        out = {}
        for key, (level, limit) in self.limits.items():
            distance = depth(values, level)
            if distance.max() <= limit:
                continue
            for ratio in (0.7, 0.9, 1.0):
                radius = int(limit * ratio)
                if radius < 1:
                    continue
                _, labels = cv.connectedComponents(np.uint8(distance > radius))
                selected = np.isin(labels, np.unique(labels[distance > limit]))
                kernel = cv.getStructuringElement(
                    cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2
                )
                out[f"{key}_{ratio}"] = (cv.dilate(np.uint8(selected), kernel) > 0) & (
                    values > level
                )
        for ratio in (0.7, 0.9, 1.0):
            masks = [out[f"{k}_{ratio}"] for k in self.limits if f"{k}_{ratio}" in out]
            if len(masks) >= 2:
                out[f"agreement_{ratio}"] = np.sum(masks, axis=0) >= 2
        return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model = Thickness.learn(
        *(load_normals(args.root / group / "good") for group in ("train", "validation"))
    )
    if model is None:
        raise ValueError("No chromatic separation")
    record = evaluate_detector(args.root, model)
    with lzma.open(args.output, "xt") as stream:
        json.dump(record, stream, allow_nan=False)
