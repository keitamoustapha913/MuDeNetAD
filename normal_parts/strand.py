"""Learn local damage along a thin path between two discovered parts."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .island_appearance import discover
from .linked import band, chroma, sample_strip, supports
from .strip import StripNet


def corridor(image, layout, turn):
    im = np.ascontiguousarray(np.rot90(image, turn))
    boxes = supports(im, *layout[:2])
    if len(boxes) != 2:
        return None
    a, b = boxes
    left = round(a[0] + a[2] / 2)
    right = round(b[0] - b[2] / 2)
    if left < 0 or right > im.shape[1] or right - left < 48:
        return None
    patch = im[:, left:right]
    threshold = cv.threshold(chroma(patch), 0, 255, cv.THRESH_OTSU)[0]
    mask, color = band(im, (left, right), threshold)
    return left, patch, mask, color


def trace(region, radius):
    if region is None:
        return None
    left, patch, mask, color = region
    width = np.median(mask.sum(0))
    if not radius < width < 4 * radius:
        return None
    sample = sample_strip(patch, mask, color, radius)
    if sample is None:
        return None
    path, obs = sample
    return left, path, obs * 255


@dataclass
class Strand:
    layout: tuple
    turn: int
    radius: int
    net: StripNet

    @classmethod
    def learn(cls, train, val, seed):
        layout = discover(train)
        if layout is None or layout[2] != 2:
            return None
        delta = np.median(
            [
                np.abs(np.diff(supports(im, *layout[:2])[:, :2], axis=0)[0])
                for im in train[:: max(1, len(train) // 24)]
            ],
            axis=0,
        )
        turn = int(delta.argmax())
        regions = [corridor(im, layout, turn) for im in train]
        widths = [np.median(r[2].sum(0)) for r in regions if r is not None]
        if len(widths) < 0.9 * len(train) or np.median(widths) < 4:
            return None
        radius = round(float(np.median(widths)) * 0.4)
        samples = [s[2] for r in regions if (s := trace(r, radius)) is not None]
        if len(samples) < 0.9 * len(train):
            return None
        with torch.random.fork_rng(devices=[]):
            net = StripNet.learn(seed, samples)
        if net is None:
            return None
        net.calibrate(
            [
                s[2]
                for im in val
                if (s := trace(corridor(im, layout, turn), radius)) is not None
            ]
        )
        return cls(layout, turn, radius, net)

    @property
    def limits(self):
        return {
            "radius": self.radius,
            "turn": self.turn,
            "thresholds": self.net.limits.tolist(),
        }

    def masks(self, image):
        sample = trace(corridor(image, self.layout, self.turn), self.radius)
        if sample is None:
            return {}
        left, path, obs = sample
        mask = np.zeros(np.rot90(image, self.turn).shape[:2], dtype="f")
        if not self.net.localize(path, obs, mask[:, left : left + len(path)]):
            return {}
        return {"local": np.rot90(mask > 0, -self.turn)}


def prefer_local(previous, local, pixels):
    """Protect whole-image conflicts and already localized predictions."""
    return local > 0 and (
        previous == 0 or max(10 * local, pixels / 20) < previous < pixels / 2
    )


@dataclass
class StrandInspector:
    prior: object
    strand: Strand | None

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed):
        from .island_segment import SegmentInspector

        return cls(
            SegmentInspector.learn(train, val, seed), Strand.learn(train, val, seed)
        )

    def predict(self, image):
        previous = self.prior.predict(image)
        if self.strand is not None:
            local = self.strand.masks(image).get("local")
            if local is not None and prefer_local(
                previous.sum(), local.sum(), previous.size
            ):
                return local
        return previous
