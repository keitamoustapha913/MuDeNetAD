"""Use an independent synthetic training run to confirm enlarged shapes."""

from dataclasses import dataclass

import cv2 as cv
import torch

from .magnified_parts import MagnifiedParts
from .scale_transfer import ScaleTransfer, fit


def confirmed(first, second):
    return 2 * (first & second).sum() > (first | second).sum()


@dataclass
class MagnifiedPair:
    primary: MagnifiedParts
    other: ScaleTransfer
    limits: dict

    @classmethod
    def learn(cls, compact, train, val, seed):
        primary = MagnifiedParts.learn(compact, train, val, seed)
        if primary is None:
            return None
        _, mask = cv.threshold(compact.template, 0, 1, cv.THRESH_OTSU)
        if mask.mean() > 0.5:
            mask = 1 - mask
        with torch.random.fork_rng(devices=[]):
            net = fit(train, (compact.tiles, mask), seed + 1, 700)
        return cls(primary, ScaleTransfer(net, 0.0), primary.limits)

    def masks(self, image):
        options = self.primary.masks(image)
        a = options["guarded"]
        if not a.any():
            return options
        labels, _ = self.other.fields(image)
        alternate = cv.resize(
            labels.astype("float32"), image.shape[1::-1], interpolation=cv.INTER_NEAREST
        ).astype("int32")
        for i in range(1, int(labels.max()) + 1):
            b = alternate == i
            if confirmed(a, b):
                options.update(
                    paired=a,
                    intersection=a & b,
                    union=a | b,
                    projected=options["extended"],
                )
                break
        return options
