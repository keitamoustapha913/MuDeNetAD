"""Combine three binary outlines using their joint pixel counts alone."""

import numpy as np


def policy(counts, method):
    if method not in (
        "original",
        "replace",
        "pair",
        "guard",
        "majority",
        "trim",
        "compact",
        "contained",
        "extend",
    ):
        raise ValueError(method)
    groups = np.arange(8)
    base, a, b = [(groups & bit) > 0 for bit in (1, 2, 4)]
    if method == "original":
        return base
    if method == "replace":
        return a
    if method == "pair":
        return a if agrees(counts, a, b) else base
    if not (
        agrees(counts, base, a) and agrees(counts, base, b) and agrees(counts, a, b)
    ):
        return base
    if method == "guard":
        return a
    if method == "majority":
        return (a & b) | (base & (a | b))
    if method == "compact":
        if max(counts[a].sum(), counts[b].sum()) >= counts[base].sum():
            return base
        return base & (a | b)
    if method == "contained":
        if counts[a | b].sum() >= counts[base].sum():
            return base
        return base & (a | b)
    if method == "trim":
        return base & (a | b)
    if method == "extend":
        return base | (a & b)
    raise ValueError(method)


def agrees(counts, a, b):
    # Both outlines must share a strict majority of their respective pixels.
    return 2 * counts[a & b].sum() > max(counts[a].sum(), counts[b].sum())


def combine(base, a, b, method):
    if any(m.dtype != bool or m.shape != base.shape for m in (base, a, b)):
        raise ValueError("Expected aligned Boolean masks")
    labels = base.astype("uint8") + 2 * a.astype("uint8") + 4 * b.astype("uint8")
    counts = np.bincount(labels.ravel(), minlength=8)
    return policy(counts, method)[labels]


class SpatialReview:
    """Optional review that preserves the prior on unconfirmed photographs."""

    def __init__(self, primary, witness):
        self.primary = primary
        self.witness = witness

    @classmethod
    def learn(cls, train, valid):
        from context_weave import WeaveReview

        return cls(
            WeaveReview.learn(train, valid, (42, 7)),
            WeaveReview.learn(train, valid, (13, 29)),
        )

    def refine(self, im, prior, method="contained"):
        if not prior.any():
            return prior
        a = self.primary.propose(im).get("full")
        if a is None or not a.any():
            return prior
        b = self.witness.propose(im).get("full")
        if b is None:
            return prior
        return combine(prior, a, b, method)
