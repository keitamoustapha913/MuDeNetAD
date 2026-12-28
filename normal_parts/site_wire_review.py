"""Inspect a learned thin span for breaks, overlaps, and local surface changes."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .bridge import ends, measure
from .bridge_surface import split_span, strip
from .strip import StripNet


def profile(im, boxes, b):
    if len(boxes) != 2:
        return None
    a, c = boxes
    left = a[0] + a[2]
    if c[0] - left < b.gap * 0.75:
        return None
    mask, points, _ = measure(im, boxes, b.cut)
    if points is None:
        return None
    width = max(1, round(b.width))
    counts = mask.sum(0).astype("f")
    counts[:width] = counts[-width:] = 0
    return left, mask, cv.blur(counts, (1, width)).ravel()


def overlap(shape, row, limit):
    if row is None:
        return None
    left, mask, counts = row
    x = np.flatnonzero(counts > limit)
    if not len(x) or np.ptp(x) > len(counts) / 2:
        return None
    y = np.where(mask[:, x])[0]
    if not len(y):
        return None
    out = np.zeros(shape, bool)
    out[y.min() : y.max() + 1, left + x.min() : left + x.max() + 1] = True
    return out


def learned(im, row, net):
    if row is None:
        return None
    x, path, obs = row
    score = np.zeros(im.shape[:2], "f")
    if not net.localize(path, obs, score[:, x : x + len(path)]):
        return None
    values, bins = net.field(obs)
    margin = values - net.limits[bins, None]
    margin[bins < 3] -= 1.2
    if margin.max() <= 0.3:
        return None
    return cv.dilate(np.uint8(score > 0), np.ones((3, 5), "B")) > 0


def preserve(prior, local, axis=0):
    if local is None:
        return prior
    area = local.sum()
    if prior.sum() > area and (local & prior).sum() > 0.5 * area:
        # Prefer a local outline when a broad warning follows the entire span.
        frame = prior.T if axis else prior
        _, _, width, height = cv.boundingRect(frame.astype("B"))
        if width > 4 * height and prior.sum() > 4 * area:
            return local
        return prior
    return local


@dataclass
class Filament:
    bridge: object
    net: StripNet
    limit: float
    names = ("filament_neural", "filament_break", "filament_adaptive")

    @classmethod
    def learn(cls, visible, train, val, seed):
        if visible is None or not len(train) or not len(val):
            return None
        b = visible.bridge

        def samples(images):
            for image in images:
                im = b.orient(image)
                row = strip(im, ends(im, b.cut), b)
                if row is not None:
                    yield row[2]

        maxima = []
        for image in val:
            im = b.orient(image)
            boxes = ends(im, b.cut)
            if split_span(im, boxes, b) is not None:
                return None
            row = profile(im, boxes, b)
            if row is not None:
                maxima.append(row[2].max())
        if len(maxima) < 0.8 * len(val):
            return None
        with torch.random.fork_rng(devices=[]):
            net = StripNet.learn(seed, list(samples(train)))
        if net is None:
            return None
        net.calibrate(samples(val))
        return cls(b, net, max(maxima))

    def options(self, image, prior):
        if prior.mean() > 0.25:
            return [prior] * len(self.names)
        b = self.bridge
        im = b.orient(image)
        boxes = ends(im, b.cut)
        patch = learned(im, strip(im, boxes, b), self.net)
        gap = split_span(im, boxes, b)
        refined = overlap(im.shape[:2], profile(im, boxes, b), self.limit)
        if refined is None and gap is not None:
            refined = split_span(im, boxes, b, tapered=True)
        choices = [
            patch,
            gap if gap is not None else patch,
            refined if refined is not None else patch,
        ]
        return [
            preserve(prior, b.orient(z) if z is not None else None, b.axis)
            for z in choices
        ]
