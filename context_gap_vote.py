"""Measure whether a proposed gap persists under rotations and reflections."""

import cv2 as cv
import numpy as np
import torch

from context_density import project
from context_gap import discover, reduce_gray, train


@torch.no_grad()
def votes(net, mask):
    # All eight views share the same fitted parameters.
    t = torch.from_numpy(mask.astype("f"))[None, None]
    views = []
    for k in (0, 1):
        a = t.rot90(k, (2, 3))
        flips = [(), (2,), (3,), (2, 3)]
        batch = torch.cat([a.flip(dims) for dims in flips])
        z = net(batch)
        views.extend(
            u.flip(dims).rot90(-k, (2, 3))[0, 0].numpy()
            for u, dims in zip(z.split(1), flips, strict=True)
        )
    return np.stack(views)


def strongest(field, missing):
    support = (field > 0) & missing
    n, labels = cv.connectedComponents(support.astype("uint8"))
    mass = np.bincount(labels[support], field[support], minlength=n)
    best = int(mass.argmax())
    return float(mass[best]), support & (labels == best)


def options(net, mask):
    fields = votes(net, mask)
    for name, z in [
        ("mean", fields.mean(0)),
        ("median", np.median(fields, 0)),
        ("minimum", fields.min(0)),
        ("majority", (fields > 0).sum(0) - 4),
    ]:
        yield name, *strongest(z, ~mask)


class VoteReview:
    def __init__(self, stack, valid, threshold, seed):
        self.threshold = threshold
        self.net = train(stack > threshold, seed)
        self.limits = {}
        for im in valid:
            for name, v, _ in options(self.net, im > threshold):
                self.limits[name] = max(v, self.limits.get(name, 0))

    def options(self, image):
        for name, v, mask in options(self.net, reduce_gray(image) > self.threshold):
            if v > self.limits[name]:
                yield name, project(mask, image.shape[:2])

    @classmethod
    def learn(cls, images, validation, seed):
        stack = np.stack([reduce_gray(im) for im in images[::6]])
        upper = discover(stack)
        if upper is None or min(stack.shape[1:]) < 64:
            return None
        return cls(stack, np.stack([reduce_gray(im) for im in validation]), upper, seed)

    def refine(self, image, prior, radius=0):
        if prior.any():
            return prior
        mask = dict(self.options(image)).get("mean")
        if mask is None:
            return prior
        return expand(mask, radius) if radius else mask


def expand(mask, radius):
    size = 2 * radius + 1
    return cv.dilate(
        mask.astype("uint8"), cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size))
    ).astype(bool)
