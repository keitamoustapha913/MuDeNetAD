"""Model signed changes in local appearance away from touching boundaries."""

from itertools import pairwise

import cv2 as cv
import numpy as np
import torch

from . import change_regions, interior_scales, surface_choice
from . import interior_flow as flow


def tones(im):
    b, g, r = cv.split(im.astype("f"))
    v = np.dstack([(b + g + r) / 3, r - g, g - b])
    smooth = [cv.blur(v, (w, w)) for w in [3, 11, 31, 61]]
    features = [smooth[0], *[a - b for a, b in pairwise(smooth)]]
    for w in [5, 17]:
        residual = v - cv.blur(v, (w, w))
        features.append(np.log1p(cv.blur(abs(residual), (11, 11))))
    return np.dstack(features)[::3, ::3].copy()


def cores(distance, part, margin):
    size = int(2 * margin + 1)
    peaks = (
        (cv.dilate(distance, np.ones((size, size), "B")) == distance)
        & (distance > margin)
        & part
    )
    core = np.zeros_like(distance, "B")
    for y, x in zip(*np.where(peaks), strict=True):
        cv.circle(core, (int(x), int(y)), round(float(distance[y, x]) - margin), 1, -1)
    return core[::3, ::3] > 0


def supports(im, part, margin):
    distance = flow.depth(im)
    base = (part & (distance > margin) & (flow.border_distance(part) >= margin))[
        ::3, ::3
    ]
    return (
        base,
        base & cores(distance, part, margin),
        base & cores(distance, part, 0.75 * margin),
    )


def extend(score, broad):
    """Retain the wider outline only if it includes the core trigger."""
    if broad.max() <= 0:
        return score
    _, labels = cv.connectedComponents((broad >= 0.3 * broad.max()).astype("B"))
    if labels.flat[score.argmax()] == labels.flat[broad.argmax()]:
        return broad
    return score


def fit_images(train, valid, *, audit=False):
    if len(train) < 5 or not len(valid):
        return None
    areas = change_regions.stable(train)
    idx, _, _ = surface_choice.choose(train, areas, 42)
    if idx is None:
        return None
    mask = areas[idx]
    crop = flow.region(mask)
    part = mask[crop]
    margin = interior_scales.margin((im[crop] for im in train), part)
    if margin is None or margin <= 0:
        return None
    bank = np.concatenate(
        [tones(im[crop])[supports(im[crop], part, margin)[1]] for im in train[::3]]
    )
    if len(bank) < 2:
        return None
    models = [flow.density.fit(bank, s) for s in flow.SEEDS]

    @torch.no_grad()
    def fields(image):
        im = image[crop]
        masks = supports(im, part, margin)
        active = masks[0]
        scores = np.zeros((len(models), *active.shape), "f")
        if active.any():
            z = torch.from_numpy(tones(im)[active])
            for layer, (net, mu, sd) in zip(scores, models, strict=True):
                layer[active] = net((z - mu) / sd).numpy()
        return np.stack(
            [[cv.blur(f * m, (7, 7)) for f in scores] for m in masks]
        ), scores

    limits = np.max([fields(im)[0].max((2, 3)) for im in valid], axis=0)
    if not np.isfinite(limits).all() or limits.min() <= 0:
        return None

    def candidates(image):
        pooled, raw = fields(image)
        joint = (pooled / limits[:, :, None, None]).min(1)

        def render(score):
            out = np.zeros_like(mask, bool)
            out[crop] = list(flow.outlines(score, part))[-1]
            return out

        def projection(size):
            if joint[-1].max() <= 1:
                return np.zeros_like(mask, bool)
            broad = np.stack([cv.blur(f, (size, size)) for f in raw]).min(0)
            return render(extend(joint[-1], broad))

        if audit:
            for score in joint:
                yield render(score) if score.max() > 1 else np.zeros_like(mask, bool)
            yield projection(2 * round(margin / 3) + 1)
        yield projection(max(interior_scales.WIDTHS))

    if audit:
        return candidates

    def predict(image, prior):
        if prior.any():
            return prior
        return next(candidates(image))

    return predict
