"""Recognize damage on a surface selected by synthetic validation."""

from . import blemish, surface_agreement, surface_indent
from .surface_border import Border


def fit(train, valid, seed, border_refinement=False):
    mask = blemish.region(train)
    if mask is None:
        return None
    check = fit_region(train, valid, mask, seed)
    border = Border.fit(train, mask, seed) if border_refinement else None
    if border is None:
        return check

    def predict(image, prior):
        if prior.any():
            return prior
        return border.refine(image, check(image, prior))

    return predict


def fit_region(train, valid, mask, seed):
    ordinary = blemish.learn(train, mask, seed)
    limits = blemish.limits_from(
        [blemish.peaks(surface_indent.layers(ordinary, mask, im)) for im in valid]
    )
    models = {
        s: blemish.learn(train, mask, s, damage=surface_indent.damage)
        for s in (seed, surface_agreement.PARTNERS[seed])
    }
    calibration = surface_agreement.calibrate(
        [surface_agreement.responses(models, mask, im) for im in valid]
    )

    def predict(image, prior):
        if prior.any():
            return prior
        response = surface_agreement.responses(models, mask, image)
        result = surface_agreement.localize(response, calibration, mask, prior, prior)
        if result.any():
            return result
        fields = surface_indent.layers(ordinary, mask, image)
        _, pair = surface_indent.candidates(fields, limits)
        return prior if pair is None else pair[0]

    return predict
