"""Recheck low-contrast attachments and learn local displacements on discovered spans."""

import numpy as np
import torch

from .bridge import Bridge, ends, measure
from .path_shift import PathShift, fit, strongest, windows


def inspect_span(b, image):
    im = b.orient(image)
    boxes = ends(im, b.cut)
    if len(boxes) != 2:
        return None
    left = boxes[0][0] + boxes[0][2]
    length = boxes[1][0] - left
    if length < 0.75 * b.gap:
        return None
    mask, points, color = measure(im, boxes, b.cut)
    if not mask.any() or mask.sum() > b.thick * length * 1.5:
        return None
    return left, mask, points, color


def bank(b, images):
    out = []
    for im in images:
        item = inspect_span(b, im)
        if item is not None and item[2] is not None:
            w = windows(item[1], b.width)
            if w is not None:
                out.append(w)
    return out


class Relink:
    @classmethod
    def learn(cls, train, val, seed):
        b = Bridge.learn(train, val, seed)
        if b is None:
            return None
        samples = bank(b, train)
        if len(samples) < 0.9 * len(train):
            return None
        self = cls()
        self.bridge = b
        self.shift = PathShift((), 0, b.width, fit(torch.cat(samples), seed), 0)
        self.shift.limit = max(
            strongest(self.shift.score(w)[0])[0] for w in samples + bank(b, val)
        )
        return self

    def options(self, image):
        b = self.bridge
        item = inspect_span(b, image)
        if item is None:
            return {}
        left, mask, points, color = item
        if points is None:
            # Use the observed span colour to recover a weak end independently of the supports.
            cut = min(b.cut, float(np.ptp(color)))
            opts = b.options(image, span_cut=cut)
            for key in ("type", "position"):
                if key in opts:
                    return {"attachment": opts[key]}
            return {}
        out = self.shift.project(mask, left, b.orient(image).shape[:2])
        return {
            k: v.T if b.axis else v
            for k, v in out.items()
            if k in ("learned", "center")
        }

    def predict(self, image, prior):
        if prior.any():
            return prior
        opts = self.options(image)
        return opts.get("attachment", opts.get("learned", prior))
