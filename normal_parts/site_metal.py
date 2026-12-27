"""Combine changes across aligned parts with unexpected material outside them."""

import torch

from . import mobile_copy as texture
from . import mobile_glare as glare
from .mobile_residue import MobileResidue
from .site_route import discover_route


def select(prior, bright, agreement, scores, limits, middle, method="combined"):
    minimum, peaks = limits
    unusual = {k: scores[k] > v for k, v in peaks.items()}
    shrink = prior > bright and (unusual["2"] or method == "unconfirmed")
    if (
        method in ("combined", "profile", "unconfirmed")
        and bright
        and (not prior or shrink)
    ):
        return "profile"
    if method in ("profile", "unconfirmed") or agreement < minimum:
        return None
    if all(unusual.values()) and middle > prior:
        return "strong"
    if method != "strong" and not prior and unusual["1"]:
        return "weak"
    return None


def calibrate(model, train, val, seed):
    examples = [[a for a, _ in glare.strips(model, im)] for im in train]
    shape = glare.geometry(a for row in examples for a in row)
    cal = [
        glare.scores(glare.measure(((a, None) for a in row), shape)) for row in examples
    ]
    cal.extend(
        glare.scores(glare.measure(glare.strips(model, im), shape)) for im in val
    )
    with torch.random.fork_rng(devices=[]):
        net = texture.train_copy(train, model, seed)
    metric, levels = texture.learn_metric(model, net, train)
    reference = []
    for im in val:
        opts = texture.candidates(model, net, im, metric, levels)
        reference.append(
            (texture.agreement(model, im), {k: v[0] for k, v in opts.items()})
        )
    return (
        shape,
        glare.limits_from(cal),
        net,
        metric,
        levels,
        texture.limits_from(reference),
    )


def refine(model, fit, im, old):
    shape, threshold, net, metric, levels, limits = fit
    found = glare.measure(glare.strips(model, im), shape)
    bright = None
    if glare.scores(found)["minimum"] > threshold["minimum"]:
        bright = glare.outline(old.shape, found["minimum"], shape[1])
    opts = texture.candidates(model, net, im, metric, levels)
    action = select(
        old.sum(),
        0 if bright is None else bright.sum(),
        texture.agreement(model, im),
        {k: v[0] for k, v in opts.items()},
        limits,
        opts["1"][1].sum(),
    )
    if action == "profile":
        return bright
    if action == "strong":
        return texture.outlines(opts["2"][1])[2]
    if action == "weak":
        return opts["1"][1]
    return old


def inspect(train, val, photos, prior, seed):
    model = (
        MobileResidue.learn(train, val, seed)
        if discover_route(train, val)[0] == "mobile"
        else None
    )
    if model is None:
        yield from prior
        return
    fit = calibrate(model, train, val, seed)
    for im, old in zip(photos, prior, strict=True):
        yield refine(model, fit, im, old)
