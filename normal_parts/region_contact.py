"""Measure mixing between neighboring materials discovered by patch origin."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .part_contrast import PartContrast
from .patch_origin import appearances, inputs


def contacts(labels, count):
    """Sum pairwise products of local class frequencies."""
    fractions = cv.blur(np.eye(count, dtype="f")[labels], (7, 7)).reshape(-1, count)
    return fractions.T @ fractions


def interior_pairs(labels, count):
    border = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    inside = ~np.isin(np.arange(count), border)
    return np.triu((contacts(labels, count) > 0) & inside[:, None] & inside[None, :], 1)


def resize(labels, shape):
    return cv.resize(np.uint8(labels), shape[::-1], interpolation=cv.INTER_NEAREST)


@dataclass
class MaterialContact:
    pairs: np.ndarray
    limits: np.ndarray
    spread: np.ndarray | None = None

    @classmethod
    def learn(cls, origin, train, val):
        count = len(origin.codes)
        pairs = interior_pairs(origin.labels, count)
        limits = np.zeros((count, count))
        observations = []
        if pairs.any():
            for split in (train, val):
                for im in split:
                    predicted, _ = origin.measure(inputs(im))
                    observations.append(contacts(predicted, count))
            return cls(
                pairs,
                np.max(observations, 0),
                np.std(observations, 0, dtype=np.float64),
            )
        return cls(pairs, limits, limits.copy())

    def mixed(self, origin, predicted, coverage, *, guarded=False, supported=False):
        count = len(origin.codes)
        changed = coverage < origin.coverage
        active = self.pairs & (changed[:, None] | changed[None, :])
        if supported:
            present = coverage > 1 - origin.coverage
            active &= present[:, None] & present[None, :]
        threshold = self.limits
        if guarded and self.spread is not None:
            threshold = threshold + 3 * self.spread
        excess = contacts(predicted, count) > threshold
        return np.flatnonzero((active & excess).any(0) | (active & excess).any(1))


def confirm_inventory(scan, image, prior):
    """Veto a color-based absence only when all expected types are visible."""
    inv = scan.inventory
    if inv is None or not prior[inv.region].all():
        return prior
    row = np.column_stack(scan.detector.locate(image))
    if (row[:-1, 2] < inv.vacancy.threshold).any():
        return prior
    kinds, margin = inv.net.identify(appearances(image, row, inv.radius)[None])
    counts = np.bincount(kinds[0], minlength=len(inv.net.expected))
    if margin[0] < inv.net.limit or not np.array_equal(counts, inv.net.expected):
        return prior
    # Distinguish an inferred absence from direct evidence of displaced material.
    base = scan.base.masks(image, row)["path"]
    direct = scan.origin.masks(image, base)["origin"]
    return (prior & ~inv.region) | (direct & inv.region)


@dataclass
class RegionContact:
    prior: PartContrast
    contact: MaterialContact | None

    @classmethod
    def learn(cls, train, val, seed=42):
        prior = PartContrast.learn(train, val, seed)
        origin = prior.prior.prior.logical.origin
        return cls(
            prior,
            MaterialContact.learn(origin, train, val) if origin is not None else None,
        )

    @property
    def scan(self):
        return self.prior.prior.prior.logical

    def masks(self, image, *, supported=False):
        prior = self.prior.predict(image)
        if self.contact is None:
            return dict.fromkeys(
                ("prior", "expected", "visible", "confirmed", "joined", "guarded"),
                prior,
            )
        scan = self.scan
        origin = scan.origin
        predicted, coverage = origin.measure(inputs(image))
        ids = self.contact.mixed(origin, predicted, coverage)
        expected = resize(np.isin(origin.labels, ids), prior.shape) > 0
        visible = resize(np.isin(predicted, ids), prior.shape) > 0
        confirmed = confirm_inventory(scan, image, prior)
        strict = self.contact.mixed(
            origin, predicted, coverage, guarded=True, supported=supported
        )
        union = np.isin(origin.labels, strict) | np.isin(predicted, strict)
        return {
            "guarded": confirmed | (resize(union, prior.shape) > 0),
            "prior": prior,
            "expected": prior | expected,
            "visible": prior | expected | visible,
            "confirmed": confirmed,
            "joined": confirmed | expected | visible,
        }

    def predict(self, image):
        return self.masks(image)["joined"]
