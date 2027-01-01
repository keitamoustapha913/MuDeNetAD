"""Follow a learned span and segment local departures from its typical cross-section."""

import cv2 as cv
import numpy as np
import torch

from .linked import sample_strip
from .shared_span import Span
from .strip import StripNet


class Line:
    def __init__(self, span):
        self.span = span
        self.radius = max(1, round(span.thick / 2))

    def sample(self, image):
        im = np.rot90(image, self.span.turn)
        b = self.span.detect(im)
        if len(b) != 2:
            return None
        if b[1, 0] - b[0, 0] <= self.span.width + 2:
            return None
        (l, r), mask, c = self.span.observe(im, b)
        obs = sample_strip(im[:, l:r], mask, c[-1], self.radius)
        if obs is None:
            return None
        path, z = obs
        return (
            l,
            path,
            np.rint(z * 255).astype("B"),
            max(
                mask.sum() / (r - l),
                np.median(len(mask) - mask.argmax(0) - mask[::-1].argmax(0)),
            ),
        )

    @classmethod
    @torch.random.fork_rng(devices=[])
    def learn(cls, train, valid, seed, span=None):
        span = span or Span.learn(train, valid, seed)
        if span is None:
            return None
        self = cls(span)

        def examples(images):
            return [s[2] for im in images if (s := self.sample(im)) is not None]

        self.net = StripNet.learn(seed, examples(train))
        if self.net is None:
            return None
        self.net.calibrate(examples(valid))
        return self

    def options(self, image):
        s = self.sample(image)
        if s is None:
            return
        l, path, z, width = s
        v, bins = self.net.field(z)
        ratio = v / self.net.limits[bins, None]
        if ratio.max() <= 1:
            return
        for prefix, margin in [
            ("all", 0),
            ("single", 0),
            ("inside", 1),
            ("center", 2),
            ("core", 1),
            ("middle", 1),
        ]:
            if prefix != "all" and width > self.span.range[1]:
                continue
            seeds = (ratio > 1) & (bins[:, None] >= margin)
            if prefix in ("core", "middle"):
                half = self.radius // 2 if prefix == "core" else 0
                seeds &= np.abs(np.arange(z.shape[1]) - self.radius) <= half
            if seeds.any():
                yield from self.outlines(image, l, path, v, seeds, prefix, ratio)

    def outlines(self, image, l, path, v, seeds, prefix, ratio):
        out = np.zeros(np.rot90(image, self.span.turn).shape[:2], "B")
        _, labels = cv.connectedComponents(np.uint8(v > 0))
        keep = np.isin(labels, np.unique(labels[seeds]))
        x, u = np.where(keep)
        y = np.rint(path[x]).astype(int) + u - self.radius
        out[y.clip(0, len(out) - 1), l + x] = 1
        for key, d in [("raw", 0), ("expand", self.radius // 2), ("wide", self.radius)]:
            m = cv.dilate(
                out, cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))
            )
            yield (
                prefix + key,
                (float(ratio[seeds].max()), np.rot90(m, -self.span.turn) > 0),
            )


def select(prior, options):
    if not prior and "coreexpand" in options:
        return "coreexpand"
    return None


class LineReview:
    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_face import FaceReview
        from .shared_period import TextureReview

        prior = TextureReview.learn(train, valid, seed)
        stage = prior
        while stage is not None and not isinstance(stage, FaceReview):
            stage = getattr(stage, "prior", None)
        if stage is None or stage.faces is None:
            return cls(prior, None)
        return cls(prior, Line.learn(train, valid, seed, stage.faces.span))

    def predict(self, image):
        prior = self.prior.predict(image)
        if self.model is None or prior.any():
            return prior
        options = dict(self.model.options(image))
        key = select(0, {k: (s, m.sum()) for k, (s, m) in options.items()})
        return prior if key is None else options[key][1]
