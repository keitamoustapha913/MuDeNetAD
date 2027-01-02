"""Compare learned shading weights with and without reflection agreement."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .shared_surface_shading import Review, candidates, collect, edit, response

WEIGHTS = np.linspace(0, 1, 21)


def scores(values):
    strength, texture = values[:2]
    return strength**WEIGHTS * texture ** (1 - WEIGHTS)


def fit(net, banks, healthy, seed):
    limits = {}
    for role, images in healthy.items():
        observations = [
            scores(v)
            for image, z in zip(images, response(net, images), strict=True)
            for _, v in candidates(image, z)
        ]
        if observations:
            limits[role] = np.max(observations, axis=0)

    quality = np.zeros_like(WEIGHTS)
    for mode in ("tear", "pit"):
        rng = np.random.default_rng(seed + 33)
        for role, images in banks.items():
            if role not in limits:
                continue
            edited, targets = zip(*(edit(im, rng, mode) for im in images), strict=True)
            for im, target, z in zip(
                edited, targets, response(net, edited), strict=True
            ):
                out = np.zeros((len(WEIGHTS), *target.shape), bool)
                for m, v in candidates(im, z):
                    out[scores(v) > limits[role]] |= (
                        cv.resize(m.astype("f"), target.shape[::-1]) > 0.5
                    )
                quality += (
                    2
                    * (out * target).sum((1, 2))
                    / np.maximum(1, target.sum() + out.sum((1, 2)))
                )
    best = min(range(len(WEIGHTS)), key=lambda i: (-quality[i], abs(WEIGHTS[i] - 0.5)))
    return best, {k: v[best] for k, v in limits.items()}


@dataclass
class Comparison(Review):
    modes = ("calibrated", "learned", "agreement")
    index: int = 0
    cutoffs: dict | None = None

    @classmethod
    def from_review(cls, review, train, valid, extra, seed):
        banks = collect(train, review.parts)
        healthy = {k: list(v) for k, v in banks.items()}
        for group in (valid, extra):
            for role, images in collect(group, review.parts).items():
                if role in healthy:
                    healthy[role].extend(images)
        index, cutoffs = fit(review.net, banks, healthy, seed)
        return cls(
            review.parts, review.net, review.thresholds, review.extended, index, cutoffs
        )

    def accepts(self, role, v):
        return scores(v)[self.index] > self.cutoffs.get(role, np.inf)

    def decisions(self, role, image, z):
        reflected = None
        for mask, v in candidates(image, z):
            learned = self.accepts(role, v)
            if learned and reflected is None:
                other = cv.flip(image, 1)
                reflected = np.zeros_like(mask)
                for patch, features in candidates(
                    other, response(self.net, [other])[0]
                ):
                    if self.accepts(role, features):
                        reflected |= patch[:, ::-1]
            yield (
                mask,
                (
                    v[2] > self.extended[role],
                    learned,
                    learned and (mask & reflected).any(),
                ),
            )


def diagnose(review, image, prior, truth):
    """Count eligible crops, proposals and overlaps on a missed photo, after scoring."""
    from .shared_experts import groups

    if prior.any():
        return (1, 0, 0, 0)
    covered = proposed = matched = 0
    for role, crops in groups(image, review.parts):
        if role not in review.thresholds or not crops:
            continue
        maps = response(review.net, [c[-1] for c in crops])
        for (x, y, w, c), z in zip(crops, maps, strict=True):
            target = truth[y : y + w, x : x + w]
            covered += int(target.any())
            for mask, _ in candidates(c, z):
                proposed += 1
                patch = cv.resize(mask.astype("f"), (w, w)) > 0.5
                matched += int((patch & target).any())
    return (0, covered, proposed, matched)
