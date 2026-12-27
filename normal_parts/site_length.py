"""Recheck a surviving mobile length warning with a separate paired measurement."""

import numpy as np

from . import extent_dense
from .mobile_extent import choose


def select(stats, aligned_area, votes, area, evidence, method="combined"):
    if type(votes) is not int or not 0 <= votes <= 4:
        raise ValueError("Invalid rotation count")
    if method not in ("project", "majority", "unanimous", "combined", "loose"):
        raise ValueError(method)
    short, long = evidence["typical"]
    low, high = sorted(stats[3])
    error = abs(low - short) + abs(high - long)
    if (
        (method != "combined" or error <= evidence["tolerance"])
        and method != "project"
        and stats[1] <= 0
        and votes >= (3 if method == "majority" else 4)
    ):
        return "clear"
    if (
        method != "unanimous"
        and aligned_area
        and choose(stats)
        and (method != "combined" or aligned_area * short <= area * long)
    ):
        return "aligned"
    return "keep"


def count(model, image, stats, options):
    original = model.length.model.accepts(np.asarray(stats[3]))
    rotated = stats[-1] if options else model.rotated_votes(image)
    return int(original) + rotated


def inspect(image, prior, inventory, model):
    if model is None or not prior.any():
        return prior
    record = extent_dense.observe(image, inventory.dense)
    if record[0][2] > inventory.limits[2]:
        return prior
    raw = extent_dense.outline(
        image.shape[:2], record, inventory.limits, inventory.dense[-1]
    )
    if not np.array_equal(prior, raw) or not np.array_equal(
        prior, inventory.inspect(image)[1]
    ):
        return prior
    stats, options = model.measure(image)
    votes = count(model, image, stats, options)
    decision = select(
        stats,
        options["aligned"].sum() if options else 0,
        votes,
        prior.sum(),
        model.length.evidence,
    )
    if decision == "clear":
        return np.zeros_like(prior)
    return options.get(decision, prior)
