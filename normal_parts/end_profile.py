"""Predict which end carries a thin extension from the shape of the two ends."""

import argparse
import json
import lzma
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .axial_detail import Anchors, components, support
from .data import load_normals
from .fine_surface_check import evaluate_detector
from .part_thickness import chroma


def anchors(train):
    sample = np.stack([chroma(im)[::8, ::8] for im in train])
    level = cv.threshold(sample.reshape(-1, 1), 0, 1, cv.THRESH_OTSU)[0]
    levels = np.arange(4, 256, 8, dtype="uint8")
    table = np.ptp(
        np.stack(np.meshgrid(levels, levels, levels, indexing="ij")), 0
    ).flatten()
    values = [
        (length, area)
        for im in train[::10]
        for _, _, length, area in components(im, table, level)
    ]
    if not values:
        return None
    lengths, areas = np.array(values).T
    keep = areas > np.percentile(areas, 75) * 0.5
    return Anchors(
        table, level, float(np.median(lengths[keep])), float(np.median(areas[keep]))
    )


def widths(views, level):
    colors = np.ptp(views[:, 6:43, :16], axis=3)
    return (colors > level).sum(1).astype("f")


def features(width):
    other = width[np.arange(len(width)) ^ 1]
    return np.column_stack([width - other, width.max(1) - other.max(1)])


def orientation(z):
    def loss(weights):
        margin = z @ weights
        return np.logaddexp(
            0, -margin
        ).sum() + 0.5 * weights @ weights, weights - z.T @ expit(-margin)

    return minimize(loss, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B").x


def runs(dark):
    edges = np.diff(np.r_[0, dark, 0])
    return max(
        (
            (j - i, i)
            for i, j in zip(
                np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True
            )
        ),
        default=(0, 0),
    )


MODES = ("orientation", "prefix", "paired", "confident", "rim", "cap")


@dataclass
class Profile:
    anchor: Anchors
    net: np.ndarray
    limits: dict

    @classmethod
    def learn(cls, train, val):
        anchor = anchors(train)
        if anchor is None:
            return None
        views = np.concatenate([anchor.views(im)[0] for im in train])
        if not len(views):
            return None
        trace = support(views)
        if trace is None or not len(trace[1]):
            return None
        end, ids = trace
        w = widths(views, anchor.level)
        z = features(w)
        net = orientation(z[ids])
        gray = views[ids].mean(3)
        peak = np.median(gray[:, 21:28, 16:end].max(1))
        background = np.median(gray[:, 10:17, 16:end])
        limits = {
            "end": end,
            "light": float(background + 0.25 * (peak - background)),
            "width": np.median(w, axis=0).tolist(),
            "wide": float(np.median(w[ids].max(1))),
            "narrow": float(np.median(w[ids ^ 1].max(1))),
        }
        self = cls(anchor, net, limits)
        validation = np.max([self.analyze(im)[0] for im in val], axis=0)
        training = np.max([self.analyze(im)[0] for im in train], axis=0)
        limits["thresholds"] = {
            "validation": validation.tolist(),
            "all": np.maximum(training, validation).tolist(),
        }
        return self

    def analyze(self, im):
        views, frames = self.anchor.views(im)
        scores = np.zeros(len(MODES))
        proposals = [None] * len(scores)
        if not frames:
            return scores, proposals
        w = widths(views, self.anchor.level)
        prob = expit(features(w) @ self.net)
        end = self.limits["end"]
        wide, narrow = self.limits["wide"], self.limits["narrow"]
        expected = (wide + narrow) / 2
        light = views[:, 20:29, 15:end].mean(3).max(1)
        bright = light > self.limits["light"]
        for j, mat in enumerate(frames):
            length, start = runs(~bright[j])
            a = 15 + start
            b = a + length
            opposite = j ^ 1
            peak = w[j].max()
            other = w[opposite].max()
            # Reject windows that already include a second colored object.
            clean = (
                w[j, 13:].max() < w[j, 0]
                and w[j, 0] <= np.median(self.limits["width"][:4]) + 2
            )
            continuous = bright[j].mean() > 0.85 and not np.median(bright[opposite, :5])
            attached = (
                bright[j, :5].all()
                and peak >= wide - 1
                and other < wide + 1
                and w[j, 0] >= w[opposite, 0]
                and clean
            )
            gap = length if length >= (end - 15) / 6 else 0
            values = (
                length * prob[j],
                gap * attached,
                gap * attached * (prob[j] > 0.5),
                gap * (peak >= expected) * (other <= expected) * (prob[j] > 0.8),
                (wide - peak) * continuous * clean,
                (narrow - peak)
                * clean
                * (np.median(light[j, :4]) < self.limits["light"]),
            )
            for i, score in enumerate(values):
                if score > scores[i]:
                    scores[i] = score
                    proposals[i] = (mat, a, b)
        return scores, proposals

    def masks(self, image):
        scores, proposals = self.analyze(image)
        out = {}
        yy, xx = np.mgrid[:48, :64]
        for q, thresholds in self.limits["thresholds"].items():
            for i in np.flatnonzero(scores > thresholds):
                mat, a, b = proposals[i]
                name = MODES[i]
                for width in (2, 3):
                    if name in ("rim", "cap"):
                        center = 10 if name == "rim" else 12
                        mask = (abs(yy - 24) <= max(self.limits["width"]) / 2) & (
                            abs(xx - center) <= width + 1
                        )
                    else:
                        mask = (abs(yy - 24) <= width) & (xx >= a - 1) & (xx <= b + 1)
                    out[f"{name}_{q}_{width}"] = (
                        cv.warpAffine(mask.astype("f"), mat, image.shape[1::-1]) > 0.5
                    )
        return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model = Profile.learn(
        *(load_normals(args.root / group / "good") for group in ("train", "validation"))
    )
    if model is None:
        raise ValueError("No recurring ends")
    record = evaluate_detector(args.root, model)
    with lzma.open(args.output, "xt") as stream:
        json.dump(record, stream, allow_nan=False)
