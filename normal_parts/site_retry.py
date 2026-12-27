"""Measure local displacements again when color contrast obscures an endpoint."""

from dataclasses import replace
from itertools import chain

import numpy as np
import torch

from . import span_profile as spf
from .bridge import endpoints, span
from .path_shift import strongest, windows
from .relink import Relink, inspect_span


def restore(b, image):
    item = inspect_span(b, image)
    if item is None:
        return None
    left, mask, points, color = item
    if points is not None:
        return None
    length = mask.shape[1]
    cut = min(b.cut, float(np.ptp(color)))
    recovered = span(b.orient(image), left, left + length, cut)
    if endpoints(recovered, max(1, length // 24)) is None:
        return None
    return left, recovered


class Retry(Relink):
    @classmethod
    def learn(cls, train, val, seed):
        model = super().learn(train, val, seed)
        if model is not None:
            model.calibrate(chain(train, val))
        return model

    def calibrate(self, normal):
        limit = self.shift.limit
        for image in normal:
            item = restore(self.bridge, image)
            if item is None:
                continue
            w = windows(item[1], self.bridge.width)
            if w is not None:
                limit = max(limit, strongest(self.shift.score(w)[0])[0])
        self.repaired = replace(self.shift, limit=limit)

    def options(self, image):
        opts = super().options(image)
        if opts:
            return opts
        b = self.bridge
        item = restore(b, image)
        if item is None:
            return {}
        left, mask = item
        out = self.repaired.project(mask, left, b.orient(image).shape[:2])
        return {
            k: v.T if b.axis else v
            for k, v in out.items()
            if k in ("learned", "center")
        }


def path(b, img):
    item = inspect_span(b, img)
    if item is None:
        return
    if item[2] is None:
        return restore(b, img)
    return item[:2]


def fitprofile(b, train, seed):
    size = round(b.width) * 4 + 1
    rows = []
    for im in train:
        item = path(b, im)
        if item is None:
            continue
        t = spf.profile(item[1], b.width)
        if t.shape[1] >= size:
            rows.append(
                np.lib.stride_tricks.sliding_window_view(t, size, axis=1).transpose(
                    1, 0, 2
                )[:: size // 2]
            )
    if not rows:
        return None
    return spf.Profile(
        None, spf.fit(torch.tensor(np.concatenate(rows)), seed), np.zeros(2)
    )


def extend(profile, b, image, prior):
    item = path(b, image)
    if item is None:
        return prior
    left, mask = item
    trace = spf.profile(mask, b.width)
    scores = profile.score(trace)[1]
    out = b.orient(prior).copy()
    crop = out[:, left : left + mask.shape[1]]
    eligible = (scores > 0) & (trace[0] >= 0.5)
    extend = spf.binary_propagation(crop.any(0) & eligible, mask=eligible)
    crop |= mask & extend & ~crop.any(0)
    return out.T if b.axis else out


class Overlap(Retry):
    @classmethod
    def learn(cls, train, val, seed):
        model = super().learn(train, val, seed)
        if model is not None:
            model.profile = fitprofile(model.bridge, train, seed)
        return model

    def options(self, image):
        opts = super().options(image)
        if self.profile is not None and "learned" in opts:
            opts["learned"] = extend(self.profile, self.bridge, image, opts["learned"])
        return opts
