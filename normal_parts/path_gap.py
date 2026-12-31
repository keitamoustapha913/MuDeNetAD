"""Estimate missing path intervals by hiding sections of healthy tracks."""

from dataclasses import dataclass

import numpy as np
import torch

from . import path_student as student


def interval(scores, floor):
    edges = np.diff(np.r_[False, scores < floor, False].astype(int))
    spans = zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True)
    return max(spans, key=lambda pair: pair[1] - pair[0], default=None)


def hidden_errors(net, images, tracks, width, floor, seed):
    """Measure how far the network still responds inside a synthetic gap."""
    rng = np.random.default_rng(seed)
    errors = []
    for image, (_, y, _) in zip(images, tracks, strict=True):
        _, patch = student.crop(image)
        w = round(width)
        mid = patch.shape[1] // 2
        if w < 1 or mid < 3 * w:
            continue
        half = rng.integers(w, mid - w + 1)
        a, b = mid - half, mid + half
        centers = np.rint((y.reshape(-1, 2).mean(1) - 0.5) / 2).astype(int)[a:b]
        direction = 1 if centers.mean() < len(patch) / 2 else -1
        rows = centers + np.arange(-w, w + 1)[:, None]
        source = rows + direction * 3 * w
        if min(rows.min(), source.min()) < 0 or max(rows.max(), source.max()) >= len(
            patch
        ):
            continue
        cols = np.arange(a, b)
        patch[rows, cols] = patch[source, cols]
        span = interval(student.response(net, patch, True).amax(0).numpy(), floor)
        if span is not None and span[0] <= mid < span[1]:
            errors.append((span[0] - a, b - span[1]))
    return np.asarray(errors).reshape(-1, 2)


def outline(shape, start, y, span, pad, width):
    a, b = span
    a -= pad
    b += pad
    if a <= 0 or b >= len(y) or a >= b:
        return None
    cols = np.arange(2 * a, 2 * b)
    mid = np.interp(cols, [(a - 1) * 2 + 0.5, b * 2 + 0.5], 2 * y[[a - 1, b]] + 0.5)
    mask = np.zeros(shape, bool)
    mask[:, cols + 2 * start] = abs(np.arange(shape[0])[:, None] - mid) < width / 2
    return mask


@dataclass
class Gap:
    net: object
    turns: int
    width: float
    floor: float
    pad: int

    @classmethod
    def fit(cls, data, net, width, seed):
        turns, images, _, tracks = data
        floor = min(
            float(student.response(net, student.crop(im)[1], True).amax(0).min())
            for group in ("train", "validation")
            for im in images[group]
        )

        def errors(group):
            return hidden_errors(net, images[group], tracks[group], width, floor, seed)

        train = errors("train")
        if not len(train):
            return None
        pad = round(float(np.median(train)))
        valid = errors("validation")
        if pad < 0 or not len(valid) or abs(valid - pad).mean() >= abs(valid).mean():
            pad = 0
        return cls(net, turns, width, floor, pad)

    def candidates(self, image):
        im = np.rot90(image, self.turns)
        crop = student.crop(im)
        if crop is None:
            return {}
        start, patch = crop
        logits = student.response(self.net, patch, True)
        span = interval(logits.amax(0).numpy(), self.floor)
        if span is None or 2 * (span[1] - span[0]) < self.width:
            return {}
        y = (
            ((logits / 0.65).softmax(0) * torch.arange(len(patch))[:, None])
            .sum(0)
            .numpy()
        )
        result = {}
        for name, pad in (("raw", 0), ("learned", self.pad)):
            m = outline(im.shape[:2], start, y, span, pad, self.width)
            if m is not None:
                result[name] = np.rot90(m, -self.turns)
        return result

    def revise(self, image, prior):
        if prior.any():
            options = self.candidates(image)
            if "learned" in options and replace(prior.sum(), options["raw"].sum()):
                return options["learned"]
        return prior


def replace(previous, raw):
    # The unextended gap must justify replacement on its own.
    return 0 < 2 * previous < raw
