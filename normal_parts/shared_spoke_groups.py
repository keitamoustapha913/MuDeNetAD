"""Learn how many evenly spaced directions to read together for inventory checks."""

from dataclasses import dataclass

import numpy as np
from torch import nn

from . import shared_extras as ext
from . import shared_roaming as roaming
from . import shared_subtypes as sub
from . import shared_tip_window as previous


def group(rays, count):
    """Average corresponding rays from equally spaced sectors around a center."""
    size, width = rays.shape[-2:]
    if count < 1 or size % count:
        raise ValueError("Group size must divide the number of rays")
    return rays.reshape(*rays.shape[:-2], count, size // count, width).mean(-3)


@dataclass
class Vote:
    count: int
    net: nn.Module
    floor: float
    limit: float

    @classmethod
    def fit(cls, rays, labels, n, seed, count):
        x = group(rays, count)
        net = sub.verifier(x[:n], labels[:n], seed)
        scores = sub.agreement(net, x, labels)
        return cls(count, net, float(scores.min()), float(np.percentile(scores, 5)))

    def accepts(self, rays, labels):
        return sub.agreement(self.net, group(rays, self.count), labels) >= self.limit


@dataclass
class Review:
    extras: ext.Extras
    votes: list[Vote]

    @property
    def best(self):
        return max(self.votes, key=lambda vote: vote.floor)

    @classmethod
    def learn(cls, images, valid, seed):
        moving = roaming.Moving.learn(images, valid, seed)
        types = sub.Subtypes.learn(moving, images, valid, seed)
        return cls.fit(ext.Extras.learn(types, images), images, valid, seed)

    @classmethod
    def fit(cls, extras, images, valid, seed):
        if extras is None or not len(images) or not len(valid):
            return None
        types = extras.types
        m = types.moving
        refs = [*images, *valid]
        _, centers = roaming.dense(m.net, list(map(roaming.thumb, refs)), m.template)
        features, rays = map(
            np.stack,
            zip(
                *(
                    sub.profiles(im, c[: m.count], len(m.template))
                    for im, c in zip(refs, centers, strict=True)
                ),
                strict=True,
            ),
        )
        labels = sub.probs(types.classifier, features).argmax(-1)
        if np.any(labels.sum(1) != types.expected):
            raise ValueError("Reference inventory differs from the learned split")
        votes = [
            Vote.fit(rays, labels, len(images), seed, 2**i)
            for i in range(rays.shape[-2].bit_length())
            if rays.shape[-2] % (2**i) == 0
        ]
        return cls(extras, votes)

    def options(self, image, prior):
        out = dict.fromkeys(("prior", "unchecked", "single", "whole", "joint"), prior)
        if prior.any():
            return out
        types = self.extras.types
        moving = types.moving
        scores, centers = roaming.dense(
            moving.net, [roaming.thumb(image)], moving.template
        )
        n = moving.count
        if scores.shape[1] <= n:
            return out
        # Keep the existing proposal, familiarity and silhouette checks unchanged.
        if scores[0, n] > types.extra:
            n = int((scores[0] > types.extra).sum())
            mask = self.extras.options(image)[0]
        else:
            mask = types.options(image)[1]
        if not mask.any():
            return out
        features, rays = sub.profiles(image, centers[0, :n], len(moving.template))
        labels = sub.probs(types.classifier, features).argmax(-1)
        out["unchecked"] = mask
        for key, vote in [
            ("single", self.votes[0]),
            ("whole", self.votes[-1]),
            ("joint", self.best),
        ]:
            if vote.accepts(rays, labels):
                out[key] = mask
        return out


@dataclass
class Inspector:
    base: previous.Inspector
    review: Review | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        layer = base
        while layer is not None and not isinstance(layer, ext.Inspector):
            layer = getattr(layer, "base", None)
        extras = layer.extras if layer is not None else None
        return cls(base, Review.fit(extras, images, valid, seed))

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior if self.review is None else self.review.options(image, prior)["joint"]
        )
