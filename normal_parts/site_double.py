"""Refine neural displacement warnings using the normal width along a span."""

from dataclasses import dataclass
from itertools import chain

import numpy as np
from scipy.ndimage import label

from .site_retry import Overlap, path


def bins(length, size):
    return np.rint(np.linspace(0, size - 1, length)).astype(int)


def profile(masks, size):
    limit = np.zeros(size, int)
    for mask in masks:
        np.maximum.at(limit, bins(mask.shape[1], size), mask.sum(0))
    return limit


def envelope(mask, limit, width):
    """Fill between the outer edges of persistently wide sections."""
    count = mask.sum(0)
    ceiling = limit[bins(len(count), len(limit))]
    groups, _ = label((ceiling > 0) & (count > ceiling))
    keep = (groups > 0) & (np.bincount(groups)[groups] >= width)
    top = mask.argmax(0)
    stop = len(mask) - mask[::-1].argmax(0)
    y = np.arange(len(mask))[:, None]
    return (y >= top) & (y < stop) & keep


@dataclass
class WidthReview:
    model: Overlap
    limit: np.ndarray

    @classmethod
    def learn(cls, train, val, seed):
        model = Overlap.learn(train, val, seed)
        if model is None:
            return None
        b = model.bridge
        masks = (
            item[1] for im in chain(train, val) if (item := path(b, im)) is not None
        )
        return cls(model, profile(masks, round(b.gap)))

    def options(self, image):
        b = self.model.bridge
        item = path(b, image)
        if item is None:
            return {}
        left, mask = item
        local = envelope(mask, self.limit, b.width)
        if not local.any():
            return {}
        out = np.zeros(b.orient(image).shape[:2], bool)
        out[:, left : left + mask.shape[1]] = local
        full = b.orient(out)
        options = {"width": full}
        warning = self.model.options(image).get("learned")
        if warning is not None and (warning & full).any():
            options["confirmed"] = full
        return options

    def refine(self, image, prior):
        return self.options(image).get("confirmed", prior) if prior.any() else prior
