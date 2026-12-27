"""Cross-check mobile inventory against neural occupancy and colour."""

from itertools import combinations

import cv2 as cv
import numpy as np

from .colour_support import expand
from .mobile_residue import grow, proposals
from .mobile_texture import strongest


def span(mask):
    return max(cv.minAreaRect(cv.findNonZero(np.uint8(mask)))[1]) if mask.any() else 0.0


def inventory(neural, long, compact):
    visible = neural & ~compact
    count, extra = strongest(visible & ~grow(long, 13))
    evidence = {"total": int(visible.sum()), "extra": count}
    if not count:
        return evidence, {}
    masks = {"isolated": extra, "all": visible}
    n, labels = cv.connectedComponents(np.uint8(long))
    if n == 3:
        partner = min(
            [labels == i for i in range(1, n)], key=lambda x: abs(span(x) - span(extra))
        )
        masks["pair"] = partner | extra
        # The unassigned item may be the only correct member of its length class.
        parts = [labels == 1, labels == 2, extra]
        spans = [span(x) for x in parts]
        i, j = min(
            combinations(range(3), 2), key=lambda ij: abs(spans[ij[0]] - spans[ij[1]])
        )
        masks["closest"] = parts[i] | parts[j]
    return evidence, {name: grow(mask, 11) for name, mask in masks.items()}


def measure(model, im):
    grad, neural, long, compact = model.fields(im)
    evidence, masks = inventory(neural, long, compact)
    responses = proposals(model.region, grad, neural, long, compact)
    if responses["net"][0] > model.limits["net"]:
        masks["net"] = responses["net"][1]
    return evidence, masks


def choose(evidence, limits, sizes, prior, mode="full"):
    if mode == "before":
        return None
    if mode in ("full", "colour", "narrow", "raw") and sizes.get("net", 0):
        learned = sizes.get("learned", 0)
        if learned and sizes.get("color", 0) >= learned / 2 and prior > 2 * learned:
            return {"narrow": "narrow", "raw": "learned"}.get(mode, "expanded")
    if (
        sizes.get("net", 0)
        or mode in ("colour", "narrow", "raw")
        or (prior and mode == "fill")
    ):
        return None
    if any(evidence[k] <= limits[k] for k in ("total", "extra")):
        return None
    if mode == "fill":
        return "pair"
    if mode == "full":
        return "closest" if "closest" in sizes else "all"
    return mode


def predict(model, colour, limits, seed, im, prior):
    evidence, opts = measure(model, im)
    seed = str(seed)
    masks = colour.options(im)
    for k, name in [("color", "color"), (seed, "learned")]:
        if masks[k].sum() > colour.limits[k]:
            opts[name] = masks[k]
    key = choose(
        evidence, limits, {k: int(v.sum()) for k, v in opts.items()}, int(prior.sum())
    )
    if key == "expanded":
        return expand(opts["learned"], 2)
    return opts.get(key, prior)


def calibrate(model, val):
    if not len(val):
        raise ValueError("Need good validation photos")
    limits = {"total": 0, "extra": 0}
    for im in val:
        evidence, _ = measure(model, im)
        limits = {k: max(limits[k], v) for k, v in evidence.items()}
    return limits
