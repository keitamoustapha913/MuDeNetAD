"""Use learned texture and scale to localize unfamiliar mobile parts."""

import cv2 as cv
import numpy as np
import torch

from . import mobile_fragment as fragment
from . import motif_zoom as zoom
from .mobile_copy import learn_metric, train_copy
from .mobile_residue import MobileResidue
from .site_route import discover_route


def calibration(template, val):
    return [zoom.scan(cv.cvtColor(im, cv.COLOR_BGR2GRAY), template)[:2] for im in val]


def limits(samples):
    values = np.asarray(samples)
    if (
        values.ndim != 2
        or values.shape[1] != 2
        or not np.isfinite(values).all()
        or not len(values)
        or (values[:, 1] <= 0).any()
    ):
        raise ValueError("Invalid normal scale measurements")
    return (
        *zoom.limits_from(values[:, 0].tolist()),
        *np.percentile(values[:, 1], [50, 75]),
    )


def enlarged(score, scale, prior, learned, expanded, reference, mode="combined"):
    low, high, median, upper = reference
    if mode == "fragment" or not prior or not learned:
        return None
    if score <= high:
        if (
            mode == "strict"
            or score <= low
            or abs(prior - learned) > expanded - learned
        ):
            return None
        if mode != "no_scale" and scale <= (median if mode == "median" else upper):
            return None
    return mode if mode in ("fixed", "learned") else "expanded"


def leftover(stats, reference, prior, mode="combined"):
    if mode not in ("fragment", "combined", "raw", "padded", "narrow", "broad"):
        return None
    action = fragment.choose(stats, reference, prior)
    if not action:
        return None
    if mode in ("raw", "padded", "narrow", "broad"):
        return mode
    if action == "broad_pad":
        return "broad"
    return "padded" if prior >= stats[0] else "narrow"


def inspect(train, val, photos, prior, seed):
    model = (
        MobileResidue.learn(train, val, seed)
        if discover_route(train, val)[0] == "mobile"
        else None
    )
    if model is not None:
        template = model.template
        net = zoom.train_zoom(train, template, seed)
        reference = limits(calibration(template, val))
        cal = [fragment.residual(model, im)[0] for im in val]
        fragment_ref = (
            fragment.limits_from(cal, model.radius)
            if any(x[0] >= model.radius**2 / 2 for x in cal)
            else None
        )
        if fragment_ref:
            with torch.random.fork_rng(devices=[]):
                copy = train_copy(train, model, seed)
            metric, levels = learn_metric(model, copy, train)
    for im, old in zip(photos, prior, strict=True):
        if model is None:
            yield old
            continue
        area = int(old.sum())
        if area:
            gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
            match = zoom.scan(gray, template)
            if match[0] > reference[0]:
                masks = zoom.outlines(gray, template, net, match)
                key = enlarged(
                    *match[:2],
                    area,
                    masks["learned"].sum(),
                    masks["expanded"].sum(),
                    reference,
                )
                if key:
                    yield masks[key]
                    continue
        if fragment_ref:
            stats, mask = fragment.residual(model, im)
            key = leftover(stats, fragment_ref, area)
            if key:
                candidate = fragment.options(model, copy, metric, levels, im, mask)[key]
                if candidate.any():
                    yield candidate
                    continue
        yield old
