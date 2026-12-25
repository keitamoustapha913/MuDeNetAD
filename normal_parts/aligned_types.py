"""Discover type relationships in registered patches without radial descriptors."""

import cv2 as cv
import numpy as np
import torch

from .nested import CountNet
from .patch_break import align, fit, patches
from .patch_search import symmetric
from .type_completion import TypeCompletion


def codes(tiles, count):
    """Average a coarse intensity grid over rotations and reflections."""
    grid = tiles.reshape(-1, 12, 4, 12, 4).mean((2, 4))
    return symmetric(grid).reshape(-1, count, 144).astype("f")


def inputs(tiles, count):
    rows = [
        cv.resize(x, (32, 32), interpolation=cv.INTER_AREA)
        for x in tiles.reshape(-1, 48, 48)
    ]
    return np.stack(rows).reshape(-1, count, 32, 32)


class AlignedTypes(TypeCompletion):
    @classmethod
    def learn(cls, mobile, train, validation, seed, *, surplus=False):
        with torch.random.fork_rng(devices=[]):
            points = [mobile.locate(im) for im in train]
            count = len(points[0]) - 1
            template, tiles = fit(patches(train, points))
            if count < 2 or not np.ptp(template):
                return None
            features = codes(tiles, count)
            teacher = CountNet.discover(features, seed)
            if teacher is None:
                return None
            labels, _ = teacher.identify(features)
            model = cls.fit(inputs(tiles, count), labels, seed)
        model.teacher = teacher
        model.template = template
        check = patches(validation, [mobile.locate(im) for im in validation])
        registered, _ = align(check, template)
        targets, _ = teacher.identify(codes(registered, count))
        views = inputs(registered, count)
        if not model.validate_context(views, targets, seed):
            return None
        own, other = model.measure(views)
        model.limit = float((1 - (own * other).sum(-1)).mean(-1).max())
        if surplus:
            from .aligned_surplus import AlignedSurplus

            mobile.registered_surplus = AlignedSurplus.learn(
                model, tiles, labels, registered
            )
        return model

    def decisions(self, tiles, count):
        """A damaged or uncertain component alone cannot establish a shortage."""
        own, other = self.measure(inputs(tiles, count))
        conflict = (1 - (own * other).sum(-1)).mean(-1)
        labels, margin = self.teacher.identify(codes(tiles, count))
        return (
            (conflict > self.limit)
            & (own.argmax(-1) != other.argmax(-1)).any(-1)
            & (margin >= 0.5 * self.teacher.limit)
            & (own.argmax(-1) == labels).all(-1)
        )

    def shortage(self, image, peaks):
        # The last proposal is always a spare, including during training.
        tiles, _ = align(patches([image], [peaks]), self.template)
        return bool(self.decisions(tiles, len(peaks) - 1)[0])
