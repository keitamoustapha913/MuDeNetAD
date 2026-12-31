"""Inspect thin shapes, surface repetition and unexplained material in a moving inventory."""

import numpy as np

from . import mobile_ends as ends
from . import mobile_pitch as pitch
from . import mobile_ridge as ridge
from . import mobile_support as support
from . import mobile_surround as surround
from .live_mobile import gray
from .mobile_counts import gray_image


def fit_pattern(raw, held, margin, ratio):
    features = [f for im in raw for f, _, _ in pitch.describe(im, margin)]
    if len(features) < 4:
        return None
    bank = pitch.transform(features)

    def inspect(im):
        rows = pitch.describe(im, margin)
        if not rows:
            return 0.0, rows, 0
        scores = pitch.distances(np.array([r[0] for r in rows]), bank)
        j = scores.argmax()
        return float(scores[j]), rows, j

    limit = 2 * max(inspect(im)[0] for im in held)

    def predict(im):
        score, rows, j = inspect(im)
        if score > limit:
            masks = pitch.outline(im, rows, j, ratio)
            if masks is not None:
                return masks[-1]
        return None

    return predict


def fit_ends(raw, held, margin, modes, ratio, seed):
    net = ends.fit_ends([list(ends.strips(im, margin)) for im in raw], modes, seed)
    if net is None:
        return None

    def inspect(im):
        return ends.locate(list(ends.strips(im, margin)), net, modes, ratio)

    limit = max([0.0] + [hit[0] for im in held if (hit := inspect(im))])

    def predict(im):
        hit = inspect(im)
        if hit and hit[0] > limit:
            return ends.masks(im.shape, hit, ratio)[0]
        return None

    return predict


def fit_support(geometry, valid, seed):
    level, sizes, _, margin, _, locate, templates, nets = surround.train_inventory(
        geometry, (seed,)
    )

    def inspect(image):
        im = gray(image)
        points = locate(gray_image(image), extra=1)
        peaks, extra = points[:-1], float(points[-1, 2])
        parts = surround.match(im, templates, level, peaks, margin, sizes)
        if min(peaks[:, 2]) < 0.52 or min(x[0] for x in parts) < 0.53:
            return extra, False, None
        bright = support.support(im, parts, sizes) > level
        prob = surround.debris.detailprob(nets[seed], surround.color(im))
        return extra, bright, support.residual(im, peaks, parts, prob, sizes, margin)

    extra_limit = limit = unchecked = 0
    for image in valid:
        extra, bright, mask = inspect(image)
        extra_limit = max(extra_limit, extra)
        if mask is not None:
            unchecked = max(unchecked, int(mask.sum()))
            if bright:
                limit = max(limit, int(mask.sum()))

    def predict(image, prior):
        extra, bright, mask = inspect(image)
        if not bright or extra > extra_limit:
            return prior
        area = int(mask.sum())
        if area <= max(1.75 * limit, 0.75 * unchecked):
            return prior
        previous = int(prior.sum())
        return mask if not previous or 1.75 * area < previous < 4 * area else prior

    return predict


def fit_texture(train, valid, seed):
    geometry = surround.geometry(train, gray_image, gray, radius_scale=2)
    if geometry is None:
        return None
    level, modes, _, margin, _, _, templates, _, raw = geometry
    held = [gray(im) for im in valid]
    limit = max(ridge.peak(im, margin)[0] for im in raw + held)

    def thin(im):
        score, row = ridge.peak(im, margin)
        if score > limit:
            return ridge.outline(im, row)[-1]
        return None

    checks = [thin]
    ratio = pitch.proportions(templates, level)
    if ratio is not None:
        checks.extend(
            [
                fit_pattern(raw, held, margin, ratio),
                fit_ends(raw, held, margin, modes, ratio, seed),
            ]
        )
    review = fit_support(geometry, valid, seed)

    def predict(image, prior):
        if not prior.any():
            im = gray(image)
            for check in checks:
                if check is not None and (mask := check(im)) is not None:
                    prior = mask
                    break
        return review(image, prior)

    return predict
