"""Learn missing intervals along locally estimated directions of paired landmarks."""

from dataclasses import dataclass

import numpy as np
import torch

from .area_landmarks import learn_landmarks
from .axis_correction import IntervalNet
from .landmark_inventory import LandmarkInventory
from .paired_direction import PairedDirection, sample
from .paired_extent import PairedExtent, aligned, lengths
from .paired_profiles import PairedProfiles


def measure(image, points, radius, detector, extent):
    theta, confidence = detector.estimate(image, points, radius)
    views, grid = sample(image, points, radius, theta[:, None], compact=False)
    ends = lengths(extent.net, views[:, 0][None])[0]
    return views[:, 0], grid[:, 0], ends, confidence


@dataclass
class AttachmentExtent:
    pair: PairedProfiles
    direction: PairedDirection
    joint: IntervalNet
    alone: IntervalNet

    @classmethod
    def learn(cls, train, val, seed):
        with torch.random.fork_rng(devices=[]):
            detector = learn_landmarks(train, seed, refine=True)
            if detector is None or detector.count != 2:
                return None
            inv = LandmarkInventory.learn(detector, val)
            if inv is None or inv.fixed:
                return None
            pair = PairedProfiles.learn(inv, train, val, seed)
            if pair is None:
                return None
            pair.extent = PairedExtent.learn(inv, pair.box, train, val, seed)
            direction = PairedDirection.learn(pair, train, val, seed)
            if direction is None:
                return None
            rows = []
            for image in train:
                points, scores = detector.locate(image)
                if scores[1] < inv.threshold:
                    continue
                views, _, ends, confidence = measure(
                    image, points[:2], inv.radius, direction, pair.extent
                )
                if confidence >= direction.floor:
                    rows.append(ends)
            if len(rows) < 8:
                return None
            nets = [
                IntervalNet.learn(np.stack(rows), views.shape[-1], seed, context=c)
                for c in (True, False)
            ]
            return cls(pair, direction, *nets)

    def inspect(self, image):
        inv = self.pair.inventory
        extent = self.pair.extent
        points, scores = inv.model.locate(image)
        if scores[1] < inv.threshold:
            return None
        points = points[:2]
        views, grid, observed, confidence = measure(
            image, points, inv.radius, self.direction, extent
        )
        if confidence < self.direction.floor:
            return None
        if observed.min() >= min(extent.expected) - extent.tolerance:
            return None
        old, original = aligned(image, points, inv.radius)
        previous = lengths(extent.net, old[None])[0]
        u = grid[:, 24, -1] - grid[:, 24, 0]
        v = original[:, 24, -1] - original[:, 24, 0]
        reverse = (u * v).sum(1) < 0
        changed = (previous - observed) > extent.tolerance
        reversed_short = bool(
            (
                reverse & changed & (observed < min(extent.expected) - extent.tolerance)
            ).any()
        )
        proposals = {}
        for name, intervals in [
            ("joint", self.joint.intervals(observed)),
            ("alone", self.alone.intervals(observed)),
            ("rule", extent.intervals(observed)),
            ("original", self.joint.intervals(previous)),
        ]:
            if name == "original":
                args = old, original, previous
            else:
                args = views, grid, observed
            if intervals:
                proposals[name] = extent.project(
                    image.shape[:2], *args, intervals, correct=True
                )
        return reversed_short, previous, observed, proposals


def confirmed(first, second, tolerance, occupied):
    """Match unordered endpoint estimates across fits on the same sampling grid."""
    if first is None or second is None:
        return False
    if occupied and not (first[0] and second[0]):
        return False
    if any("joint" not in row[3] for row in (first, second)):
        return False
    return bool(np.max(np.abs(np.sort(first[2]) - np.sort(second[2]))) <= tolerance)


@dataclass
class AttachmentInspector:
    prior: object
    models: tuple

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed, *, starts=(42, 7)):
        from .filament import FilamentInspector

        if len(starts) != 2 or starts[0] == starts[1]:
            raise ValueError("Need distinct training starts")
        prior = FilamentInspector.learn(train, val, seed)
        if prior.route != "mobile":
            return cls(prior, ())
        models = tuple(AttachmentExtent.learn(train, val, s) for s in starts)
        return cls(prior, models if all(models) else ())

    def predict(self, image):
        prior = self.prior.predict(image)
        if not self.models:
            return prior
        a, b = self.models
        first = a.inspect(image)
        if first is None or (prior.any() and not first[0]):
            return prior
        tolerance = max(m.pair.extent.tolerance for m in self.models)
        if confirmed(first, b.inspect(image), tolerance, prior.any()):
            return first[3]["joint"]
        return prior
