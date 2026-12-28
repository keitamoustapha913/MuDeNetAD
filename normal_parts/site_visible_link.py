"""Distinguish damaged supports and pale links from missing components."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import site_support as support
from .bridge import ends


def pathvalues(im, bridge):
    boxes = ends(im, bridge.cut)
    if len(boxes) != 2:
        return None
    a, b = boxes
    lo = a[0] + a[2]
    hi = b[0]
    if hi - lo < bridge.gap * 0.75:
        return None
    width = max(1, round(bridge.width))
    brightness = im[:, lo:hi].min(2).astype("f")
    smooth = cv.blur(brightness, (width, width))
    return lo, smooth.max(0), smooth.argmax(0)


def pale(im, bridge, cut):
    result = pathvalues(im, bridge)
    if result is None:
        return None
    lo, s, idx = result
    if np.median(s) <= cut:
        return None
    valid = s > cut
    x = np.arange(len(s))
    yc = np.interp(x, x[valid], idx[valid])
    y = np.arange(im.shape[0])[:, None]
    out = np.zeros(im.shape[:2], bool)
    out[:, lo : lo + len(x)] = np.abs(y - yc) < bridge.width / 2
    return out


@dataclass
class VisibleLink:
    names = ("body_only", "body_rows", "visible_link")
    bridge: object
    model: tuple
    limit: float
    maximum: float
    brightness: float

    @classmethod
    def learn(cls, link, train, val, seed):
        if link is None or not len(val):
            return None
        b = link.bridge
        found = b.cut, b.axis
        model = support.fit(train, found, seed)
        if model is None:
            return None
        scores = [
            p[0] for im in val if (p := support.proposal(im, found, model)) is not None
        ]
        peaks = [
            q[1].max() for im in val if (q := pathvalues(b.orient(im), b)) is not None
        ]
        if min(len(scores), len(peaks)) < 0.8 * len(val):
            return None
        return cls(
            b,
            model,
            max(scores),
            max(support.thickness(im, found) for im in val),
            max(peaks),
        )

    def options(self, im, prior):
        b = self.bridge
        found = b.cut, b.axis
        result = [prior] * len(self.names)
        record = support.proposal(im, found, self.model)
        if record is not None:
            score, _, coverage, masks = record
            idx = support.select(
                score, self.limit, coverage, support.thickness(im, found), self.maximum
            )
            if idx is not None:
                result = [masks[1], masks[idx], masks[idx]]
        if prior.any() and "missing" in b.options(im):
            mask = pale(b.orient(im), b, self.brightness)
            if mask is not None:
                result[-1] = b.orient(mask)
        return result
