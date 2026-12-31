"""Refine moving component outlines and inspect interrupted regions from photographs."""

from itertools import chain

import numpy as np

from . import mobile_aperture as aperture
from . import mobile_clear as clear
from . import mobile_ends as ends
from . import mobile_expand as expand
from . import mobile_pitch as pitch
from . import mobile_reflect as reflect
from . import mobile_ridge as ridge
from . import mobile_support as support
from . import mobile_surround as surround
from . import texture_dominance as dominance
from .live_mobile import gray
from .mobile_counts import gray_image


def fit_expansion(geometry, valid, seed):
    _, _, pairs, _, _, _, _, train, raw = geometry
    level, sizes, _, margin, _, locate, templates, nets = surround.train_inventory(
        geometry, (seed,)
    )
    points = {i: locate(train[i]) for i in pairs}
    data = expand.examples(raw, pairs, points, seed)
    if not len(data):
        return None
    model = expand.fit(data, seed)

    def core(image):
        im = gray(image)
        peaks = locate(gray_image(image), extra=1)[:-1]
        parts = surround.match(im, templates, level, peaks, margin, sizes)
        if (
            min(peaks[:, 2]) < 0.52
            or min(x[0] for x in parts) < 0.53
            or support.support(im, parts, sizes) <= level
        ):
            return None
        prob = surround.debris.detailprob(nets[seed], surround.color(im))
        mask = support.residual(im, peaks, parts, prob, sizes, margin)
        return im, mask, peaks, parts

    limit = max(
        (int(row[1].sum()) for image in valid if (row := core(image)) is not None),
        default=0,
    )

    def predict(image, prior):
        if not prior.any() or (row := core(image)) is None:
            return prior
        im, mask, peaks, parts = row
        area = int(mask.sum())
        if area <= 1.75 * limit or not 0.8 * area <= prior.sum() <= 1.25 * area:
            return prior
        if expand.has_hole(mask) or np.median(im[mask]) >= level:
            return prior
        return expand.proposals(
            im, mask, expand.expand(model, im, mask), peaks, parts, sizes
        )[1]

    return predict


def fit_clear(raw, held, margin, level, modes, templates, seed):
    ratio = pitch.proportions(templates, level)
    if ratio is None:
        return None
    net = ends.fit_ends([list(ends.strips(im, margin)) for im in raw], modes, seed)
    if net is None:
        return None

    def choices(im):
        rows = list(ends.strips(im, margin))
        roi = surround.accessible(im, margin).astype(bool)
        return [
            fn(rows, net, modes, ratio, level, roi)
            for fn in (clear.inspect, clear.paired)
        ]

    limits = np.max([[s for s, _ in choices(im)] for im in held], 0).clip(0)

    def predict(im, prior):
        for (score, masks), limit in zip(choices(im), limits, strict=True):
            if score > limit and prior.sum() <= 1.1 * masks[1].sum():
                prior = masks[-1]
        return prior

    return predict


def fit_aperture(raw, held, margin, seed):
    def observe(im):
        return aperture.observe(im, surround.accessible(im, margin))

    samples = [q for im in raw for q in observe(im)]
    if len(samples) < 12:
        return None
    lo, hi = aperture.bounds(samples)
    normal = [q for q in samples if lo < q[0] < hi]
    if len(normal) < 12:
        return None
    samples.extend(q for im in held for q in observe(im))
    small = max((s for r, s, *_ in samples if r <= lo), default=0.0)
    hi = max(hi, 1 + max(q[0] for q in samples))
    net = aperture.train(normal, seed)
    if net is None:
        return None

    def predict(im, prior):
        row = aperture.select(observe(im), lo, hi, small)
        if row is None:
            return prior
        edge = aperture.outer(row[0], row[-1])
        learned = aperture.contour(net, row[-1], edge)
        radius = edge if np.median(abs(learned - edge)) == 0 else learned
        return aperture.paint(im.shape, row, radius + 0.5)

    return predict


def fit_reflection(train, valid, raw, held, margin):
    high = max(ridge.peak(im, margin)[0] for im in chain(raw, held))
    limits = np.max(
        [reflect.totals(reflect.differences(im)) for im in chain(train, valid)], axis=0
    ).clip(1)

    def predict(image, im, prior):
        if not prior.any():
            return prior
        score, row = ridge.peak(im, margin)
        if score > high:
            return reflect.refine(im, row)[-1]
        hit = reflect.color(image, limits)
        if hit is not None:
            score, a, b = hit
            if score > 1.5 and 0 < a.sum() <= b.sum() <= 1.5 * a.sum():
                return b
        return prior

    return predict


def fit_outline(train, valid, seed):
    limits = np.max(
        [[v for v, _, _ in dominance.measure(im)] for im in chain(train, valid)], axis=0
    ).clip(1)
    geometry = surround.geometry(train, gray_image, gray, radius_scale=2)
    expansion = clearance = openings = reflections = None
    if geometry is not None:
        level, modes, _, margin, _, _, templates, _, raw = geometry
        held = [gray(im) for im in valid]
        expansion = fit_expansion(geometry, valid, seed)
        clearance = fit_clear(raw, held, margin, level, modes, templates, seed)
        openings = fit_aperture(raw, held, margin, seed)
        reflections = fit_reflection(train, valid, raw, held, margin)

    def predict(image, prior):
        if expansion is not None:
            prior = expansion(image, prior)
        if not prior.any():
            rows = dominance.measure(image)
            ratios = np.array([v for v, _, _ in rows]) / limits
            j = ratios.argmax()
            if ratios[j] > 1.1:
                strong, _ = dominance.outlines(rows[j])
                prior = dominance.interruption(image, j, rows[j][1], strong)
        if reflections is not None:
            im = gray(image)
            for check in (clearance, openings):
                if check is not None:
                    prior = check(im, prior)
            prior = reflections(image, im, prior)
        return prior

    return predict
