"""Find a length substitution even when the total count is correct."""

from collections import Counter
from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import endpoint_direction as endpoint
from . import extent_sets, pose_offsets
from . import length_alignment as alignment
from .length_alignment import render
from .length_completion import groups
from .pose_shortfall import SEEDS


def substitution(expected, poses):
    if len(poses) != sum(expected.values()):
        return None
    observed = Counter(q[0] for q in poses)
    surplus = list((observed - expected).elements())
    missing = list((expected - observed).elements())
    if len(surplus) != 1 or len(missing) != 1:
        return None
    return surplus[0], missing[0]


def evidence(inventory, row):
    expected = Counter(inventory)
    pairs = [substitution(expected, row[s]) for s in SEEDS]
    if pairs[0] is None or pairs[0] != pairs[1]:
        return None
    strength = min(q[1] for s in SEEDS for q in row[s])
    return pairs[0], strength


@dataclass
class Exchange:
    inventory: tuple
    sizes: np.ndarray
    span: float
    limit: float

    @classmethod
    def fit(cls, inventory, sizes, span, healthy):
        scores = [
            z[1] for row in healthy if (z := evidence(inventory, row)) is not None
        ]
        return cls(inventory, sizes, span, max(scores, default=float("-inf")))

    def predict(self, row, prior, seed, *, spatial=True):
        if prior.any():
            return prior
        result = evidence(self.inventory, row)
        if result is None or result[1] <= self.limit:
            return prior
        (extra, missing), _ = result

        # Identical instances are interchangeable. Mark all plausible extensions.
        def proposal(s):
            poses = [q[1:] for q in row[s] if q[0] == extra]
            return render(
                poses,
                self.sizes,
                [extra] * len(poses),
                [missing] * len(poses),
                self.span,
                prior.shape,
            )

        mask = proposal(seed)
        if spatial:
            other = proposal(next(s for s in SEEDS if s != seed))
            if 2 * np.count_nonzero(mask & other) <= max(mask.sum(), other.sum()):
                return prior
        return mask


@dataclass
class Direction:
    sizes: np.ndarray
    reference: np.ndarray
    nets: dict

    @classmethod
    def fit(cls, data, inventory):
        images, rows, sizes, _, reference, _ = data
        examples = endpoint.examples(images, rows, sizes, inventory=inventory)
        if examples is None:
            raise ValueError("No complete inventory for direction training")
        return cls(sizes, reference, {s: endpoint.fit(*examples, s) for s in SEEDS})

    def align(self, gray, q, seed):
        k, confidence, origin, axis, _ = q
        center = origin + axis * self.sizes[k] / 2
        angle = np.arctan2(axis[1], axis[0])
        rows = np.array([[self.sizes[k], 0, *center, angle, 0.0]])
        starts, axes = alignment.poses_for(rows, self.sizes)
        patches = alignment.crop(gray, starts, axes, self.sizes.min())
        ratio = self.sizes[k] / self.sizes.min()
        similarity = endpoint.correlation(patches, self.reference[k], ratio)
        ends = starts + axes * self.sizes[k]
        opposite = alignment.crop(gray, ends, -axes, self.sizes.min())
        rank = endpoint.rank(
            patches, similarity, ratio, self.nets[seed], opposite=opposite
        )[1]
        j = rank.argmax()
        return k, confidence, starts[j], axes[j], patches[j]

    def orient(self, image, row):
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        return {s: [self.align(gray, q, s) for q in row[s]] for s in SEEDS}


def variants(image, row, model, direction):
    blank = np.zeros(image.shape[:2], bool)
    raw = {s: model.predict(row, blank, s, spatial=False) for s in SEEDS}
    oriented = raw
    confirmed = raw
    if any(v.any() for v in raw.values()):
        refined = direction.orient(image, row)
        oriented = {s: model.predict(refined, blank, s, spatial=False) for s in SEEDS}
        # A complete normal set of repeated silhouettes contradicts the swap.
        contours = extent_sets.proposals(image, min_ratio=1.65)
        labels = tuple(sorted(k for k, _ in groups(contours, model.sizes)))
        confirmed = (
            dict.fromkeys(SEEDS, blank) if labels == model.inventory else oriented
        )
    return {
        "confirmed": confirmed,
        "raw": raw,
        "agreement": {s: model.predict(row, blank, s) for s in SEEDS},
        "oriented": oriented,
    }


def comparable(previous, proposed):
    """Keep local corrections separate from whole-region shortage warnings."""
    return previous / 2 < proposed < 2 * previous


def confidence_limits(healthy, n):
    """Separate the weakest expected pose from spare proposals on normal images."""
    limits = {}
    for seed in SEEDS:
        expected = [r[seed][n - 1][1] for r in healthy if len(r[seed]) >= n]
        extras = [r[seed][n][1] for r in healthy if len(r[seed]) > n]
        if extras and min(expected) > max(extras):
            limits[seed] = (min(expected) + max(extras)) / 2
    return limits


def reconcile(row, n, limits):
    """Ignore a weak unmatched proposal only for substitution reasoning."""
    if sorted(len(row[s]) for s in SEEDS) != [n, n + 1]:
        return row
    seed = next(s for s in SEEDS if len(row[s]) > n)
    if seed not in limits or row[seed][n][1] >= limits[seed]:
        return row
    return {**row, seed: row[seed][:n]}


@dataclass
class Revision:
    observe: object
    model: Exchange
    direction: Direction
    offset: pose_offsets.Offset | None = None
    limits: dict | None = None

    @classmethod
    def fit(cls, data, trained, *, valid=None, calibrate=False):
        observe, _, training, validation = trained
        healthy = training + validation
        limits = None
        if calibrate:
            n = len(observe.inventory)
            limits = confidence_limits(healthy, n)
            healthy = [reconcile(row, n, limits) for row in healthy]
        model = Exchange.fit(observe.inventory, data[2], data[-1], healthy)
        offset = (
            None
            if valid is None
            else pose_offsets.Offset.learn(data, observe.inventory, valid, SEEDS)
        )
        return cls(
            observe, model, Direction.fit(data, observe.inventory), offset, limits
        )

    def candidates(self, image, *, row=None):
        if row is None:
            row = self.observe(image)
        if self.limits:
            row = reconcile(row, len(self.model.inventory), self.limits)
        decision = evidence(self.model.inventory, row)
        if decision is None or decision[1] <= self.model.limit:
            return {}
        contours = extent_sets.proposals(image, min_ratio=1.65)
        labels = sorted(k for k, _ in groups(contours, self.model.sizes))
        if labels != sorted(q[0] for q in row[SEEDS[0]]):
            return {}
        refined = self.direction.orient(image, row)
        if self.offset is not None:
            refined = {s: self.offset.correct(r) for s, r in refined.items()}
        blank = np.zeros(image.shape[:2], bool)
        return {s: self.model.predict(refined, blank, s, spatial=False) for s in SEEDS}

    def predict(self, image, prior, seed, *, row=None):
        if not prior.any():
            return prior
        mask = self.candidates(image, row=row).get(seed)
        if mask is None or not comparable(prior.sum(), mask.sum()):
            return prior
        return mask
