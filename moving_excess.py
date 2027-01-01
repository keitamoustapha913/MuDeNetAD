"""Locate candidate copies responsible for a learned type surplus."""

import cv2 as cv
import numpy as np
import torch

from moving_balance import fit
from moving_exchange import describe
from normal_parts.motif_presence import place


def support(tiles, width):
    template = tiles.mean(1).median(0).values
    pixels = ((template.numpy() + 1) * 127.5).clip(0, 255).astype("uint8")
    scaled = cv.resize(pixels, (width, width), interpolation=cv.INTER_LINEAR)
    return cv.threshold(scaled, 0, 1, cv.THRESH_OTSU)[1].astype(bool)


def surplus(types, expected):
    counts = np.bincount(types, minlength=len(expected))
    return (counts > expected)[types]


class Attribution:
    def __init__(self, bank, k, width, seed):
        self.k = k
        crops = bank[:, :k]
        values = describe(crops)
        self.model = fit(values, seed)
        labels = self.model.assignments(values).argmax(-1)
        self.expected = self.model.expected.round().long().numpy()
        self.common = support(crops.flatten(0, 1), width)
        self.masks = {
            int(t): support(crops[labels == t], width) for t in labels.unique()
        }

    @torch.no_grad()
    def outlines(self, shape, points, tiles, ids):
        labels = (
            self.model.assignments(describe(tiles[None, ids])).argmax(-1)[0].numpy()
        )
        excess = surplus(labels, self.expected)
        common = [place(shape, points[i, :2], self.common) for i in ids]
        specific = [
            place(shape, points[i, :2], self.masks.get(t, self.common))
            for i, t in zip(ids, labels, strict=True)
        ]
        return {
            "last": np.logical_or.reduce(common[self.k :]),
            "all": np.logical_or.reduce(common),
            "type": np.logical_or.reduce(np.stack(common)[excess], initial=False),
            "specific": np.logical_or.reduce(np.stack(specific)[excess], initial=False),
        }


def selected(values, k, limit):
    ids = np.flatnonzero(values > limit)
    return ids[np.argsort(-values[ids], kind="stable")] if len(ids) > k else None
