"""Learn whether two proposed marks on a discovered item both support damage."""

from dataclasses import dataclass
from itertools import chain, combinations

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .shared_surface_shading import candidates, collect, response
from .shared_surface_shapes import Inspector as Previous
from .shared_surface_shapes import SplitReview, extend, slit


def features(a, b):
    # Sort each measurement so connected-component enumeration cannot affect the score.
    return np.sort(np.stack([a[:2], b[:2]]), axis=0).T[::-1].flatten().astype("f")


def examples(images, rng, twice):
    for image in images:
        edited, target = slit(image, rng)
        if twice:
            edited, second = slit(edited, rng)
            target = np.maximum(target, second)
        yield edited, target


def observations(net, examples):
    images, targets = zip(*examples, strict=True)
    for image, target, z in zip(images, targets, response(net, images), strict=True):
        marks = []
        for mask, v in candidates(image, z):
            patch = cv.resize(mask.astype("f"), target.shape[::-1]) > 0.5
            marks.append((v, target[patch].mean() > 0.5))
        for (a, first), (b, second) in combinations(marks, 2):
            yield features(a, b), float(first and second)


def local_rows(net, banks, seed):
    for twice in (True, False):
        rng = np.random.default_rng(seed + 33)
        for bank in banks.values():
            if bank:
                yield from observations(net, examples(bank, rng, twice))


def healthy_pairs(net, banks):
    for images in banks.values():
        if not images:
            continue
        for image, z in zip(images, response(net, images), strict=True):
            for (_, a), (_, b) in combinations(candidates(image, z), 2):
                yield features(a, b)


@dataclass
class Ranker:
    mean: torch.Tensor
    scale: torch.Tensor
    model: nn.Module
    limit: float

    @torch.no_grad()
    def scores(self, rows):
        x = torch.tensor(np.stack(rows))
        return self.model((x - self.mean) / self.scale).flatten().numpy()

    @classmethod
    @torch.random.fork_rng(devices=[])
    def fit(cls, rows, healthy, seed):
        if not healthy or len({y for _, y in rows}) < 2:
            return None
        torch.manual_seed(seed)
        x = torch.tensor(np.stack([v for v, _ in rows]))
        y = torch.tensor([v for _, v in rows], dtype=torch.float32)
        mean = x.mean(0)
        scale = x.std(0).clamp_min(0.001)
        model = nn.Sequential(nn.Linear(4, 12), nn.SiLU(), nn.Linear(12, 1))
        opt = torch.optim.AdamW(model.parameters(), lr=0.02)
        for _ in range(150):
            p = model((x - mean) / scale).flatten()
            loss = nn.functional.binary_cross_entropy_with_logits(p, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        ranker = cls(mean, scale, model.eval(), np.inf)
        ranker.limit = float(ranker.scores(healthy).max())
        return ranker


@dataclass
class PairReview(SplitReview):
    modes = ("original", "selective", "sum", "network", "joint")
    ranker: Ranker | None = None
    texture_limit: float = np.inf

    @classmethod
    def from_rows(cls, review, rows, healthy, seed):
        ranker = Ranker.fit(rows, healthy, seed)
        if ranker is None:
            return None
        return cls(
            review.parts,
            review.net,
            review.thresholds,
            review.extended,
            ranker,
            max(v[:2].sum() for v in healthy),
        )

    def decisions(self, role, image, z):
        limit = self.thresholds[role]
        props = list(candidates(image, z))
        strong = np.zeros_like(z, bool)
        for m, v in props:
            if v[0] > limit[0]:
                strong |= m
        linked = np.zeros((4, *z.shape), bool)
        for (m, a), (n, b) in combinations(props, 2):
            v = features(a, b)
            texture = v[:2].sum() > self.texture_limit
            learned = self.ranker.scores([v])[0] > self.ranker.limit
            old = min(a[2], b[2]) > limit[2]
            linked[[old, texture, learned, texture and learned]] |= m | n
        masks = [extend(z, linked[0], limit[0])]
        for seeds in linked:
            masks.append(
                extend(z, seeds, limit[0]) if (seeds & ~strong).any() else seeds
            )
        for i, m in enumerate(masks):
            if m.any() or strong.any():
                yield m | strong, tuple(j == i for j in range(len(self.modes)))


@dataclass
class PairExperiment:
    """Experimental learned check, retained for the controlled comparison."""

    base: Previous
    review: PairReview | None

    @classmethod
    def learn(cls, sources, images, valid, seed, *, extra=()):
        extra = list(extra)
        previous = Previous.learn(sources, images, valid, seed, extra=extra)
        old = previous.review
        if old is None:
            return cls(previous, None)
        banks = collect(images[:96], old.parts)
        healthy = collect(chain(images[:96], valid, images[96:], extra), old.parts)
        review = PairReview.from_rows(
            old,
            list(local_rows(old.net, banks, seed)),
            list(healthy_pairs(old.net, healthy)),
            seed,
        )
        return cls(previous, review)

    def predict(self, image):
        if self.review is None:
            return self.base.predict(image)
        prior = self.base.base.predict(image)
        return self.review.options(image, prior)["joint"]


class SelectiveReview(SplitReview):
    """Use the original trigger and expand only pairs adding a weak mark."""

    modes = ("selective",)

    def decisions(self, role, image, z):
        limit = self.thresholds[role]
        strong = np.zeros_like(z, bool)
        accepted = []
        for mask, v in candidates(image, z):
            if v[0] > limit[0]:
                strong |= mask
            if v[2] > limit[2]:
                accepted.append(mask)
        if len(accepted) > 1:
            seeds = np.logical_or.reduce(accepted)
            if (seeds & ~strong).any():
                strong |= extend(z, seeds, limit[0])
        if strong.any():
            yield strong, (True,)


@dataclass
class Inspector:
    """Apply selective expansion without training an unused pair network."""

    base: Previous
    review: SelectiveReview | None

    @classmethod
    def learn(cls, sources, images, valid, seed, *, extra=()):
        previous = Previous.learn(sources, images, valid, seed, extra=extra)
        old = previous.review
        if old is None:
            return cls(previous, None)
        return cls(previous, SelectiveReview(old.parts, old.net, old.thresholds))

    def predict(self, image):
        if self.review is None:
            return self.base.predict(image)
        prior = self.base.base.predict(image)
        return self.review.options(image, prior)["selective"]
