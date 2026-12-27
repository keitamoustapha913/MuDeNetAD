"""Refine mobile foreground proposals with rotation-averaged boundary evidence."""

import cv2 as cv
import numpy as np

from . import mobile_copy, mobile_polish
from .mobile_residue import grow


def sources(model, copy, metric, levels, image):
    masks = model.options(image)
    for name in ("net", "closed"):
        if name in masks:
            yield name, masks[name]
    opts = mobile_copy.candidates(model, copy, image, metric, levels)
    yield "hull", mobile_copy.outlines(opts["2"][1])[2]
    yield "copy", opts["1"][1]


def guided(image, prior, field):
    """Use confident interior pixels as foreground and exclude distant background."""
    x, y, w, h = cv.boundingRect(np.uint8(prior))
    window = np.s_[max(0, y - 18) : y + h + 18, max(0, x - 18) : x + w + 18]
    score = field[window]
    rough = prior[window]
    state = np.zeros(rough.shape, np.uint8)
    state[grow(rough, 11)] = cv.GC_PR_BGD
    state[(score > 0) | rough] = cv.GC_PR_FGD
    state[rough & (score > 2)] = cv.GC_FGD
    if not (state == cv.GC_FGD).any() or not (state == cv.GC_BGD).any():
        return prior
    cv.setRNGSeed(42)
    cv.grabCut(image[window], state, None, None, None, 4, cv.GC_INIT_WITH_MASK)
    out = np.zeros_like(prior)
    out[window] = state % 2
    return out


def proposals(net, image, prior):
    field = mobile_polish.response(net, image, prior)
    radius = cv.distanceTransform(np.uint8(prior), cv.DIST_L2, 5).max()
    colour = mobile_polish.cut(image, prior, max(2, round(0.3 * radius)))
    segment = guided(image, prior, field)
    return {
        "before": prior,
        "neural": field > 0,
        "colour": colour,
        "inside": colour & prior,
        "trim": prior & (field > -2),
        "guided": segment,
        "clipped": segment & prior,
        "vote": (colour & prior) | ((field > 0) & (colour | prior)),
    }


def choose(sizes, source, method="combined"):
    if method in sizes:
        return method
    if method == "original":
        return mobile_polish.choose(sizes, source)
    if method != "combined":
        raise ValueError(method)
    if source == "copy":
        return "before"
    if source == "hull":
        return (
            "guided"
            if sizes["neural"] > sizes["before"] and sizes["guided"] > sizes["before"]
            else "before"
        )
    if source not in ("net", "closed"):
        raise ValueError(source)
    choice = mobile_polish.choose(sizes, source)
    if choice == "before" and sizes["guided"] <= sizes["before"] and sizes["guided"]:
        return "guided"
    return choice


def refine(image, prior, source, net):
    if not prior.any() or source not in ("net", "closed", "copy", "hull"):
        return prior
    opts = proposals(net, image, prior)
    return opts[choose({q: int(v.sum()) for q, v in opts.items()}, source)]
