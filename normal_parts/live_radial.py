"""Revisit mobile inventories using radial appearance and aligned surface samples."""

import cv2 as cv
import numpy as np

from . import mobile_balance as balance
from . import mobile_chroma as chroma
from . import mobile_coating as coating
from . import mobile_counts as counts
from . import mobile_faint as faint
from . import mobile_novelty as novelty
from . import mobile_rim as rim
from . import mobile_surround as surround
from .compact_support import Support
from .live_grid import restore
from .live_mobile import gray
from .mobile_counts import gray_image


def fit_strips(geometry, train, valid):
    level, sizes, pairs, margin, _, locate, templates, _, raw = geometry
    samples = chroma.reference(train, pairs, sizes, load=lambda im: im)
    bank = np.stack([chroma.votes(z, level)[:, :, :40].sum((1, 2)) for z in samples])
    reference = np.percentile(bank, 99, axis=0)
    coverage = np.maximum.reduce(
        [
            coating.coverage(z)
            for z in coating.reference(train, pairs, sizes, load=lambda im: im)
        ]
    )

    def observe(im):
        peaks = locate(gray_image(im))
        matches = surround.match(gray(im), templates, level, peaks, margin, sizes)
        for (quality, p, d), w in zip(matches, sizes, strict=True):
            z = coating.strip(im, p, d, w)
            values = coating.coverage(z)
            if quality > 0.5:
                score, mask = chroma.evidence(
                    chroma.patch(im, p, d, w), level, reference
                )
            else:
                score, mask = 0, None
            yield score, mask, p, d, w, z, values

    high = 0
    for im in valid:
        for score, _, _, _, _, _, values in observe(im):
            high = max(high, score)
            coverage = np.maximum(coverage, values)
    subtle = max(
        faint.inspect(im, margin)[0] for im in raw + [gray(im) for im in valid]
    )

    def predict(im):
        rows = list(observe(im))
        first = second = None
        if rows:
            score, mask, p, d, w, _, _ = max(rows, key=lambda row: row[0])
            if score > 1.15 * high:
                first = chroma.project(chroma.hull(mask), im.shape[:2], p, d, w)
        best = 1.05
        for _, _, p, d, w, z, values in rows:
            score, order = coating.strongest(values, coverage)
            if score > best:
                best = score
                mask = coating.masks(z, order, [])[-1]
                second = (
                    cv.warpAffine(
                        mask.astype("B"),
                        coating.transform(p, d, w),
                        im.shape[1::-1],
                        flags=cv.INTER_NEAREST,
                    )
                    > 0
                )
        return first, second

    def weak(im):
        score, masks = faint.inspect(im, margin)
        return masks[-1] if score > subtle else None

    return predict, weak


def fit_novelty(train, valid, training, validation, k, margin, scale):
    centers, x = training
    held, y = validation
    radius = x.shape[-2] - 1
    if not novelty.band(x[:, :k].mean((0, 1, 3))) or x.shape[0] * x.shape[1] < 6:
        return None
    r = int(np.ceil(radius / scale))
    kernel = np.ones((2 * r + 1, 2 * r + 1), "B")

    def inside(im, pts):
        region = novelty.accessible(im, margin)
        interior = cv.erode(region.astype("B"), kernel)
        u, v = np.rint(2 * pts[:, :2] / scale).astype(int).T
        return interior[v, u] > 0

    def eligible(images, pts):
        return np.stack(
            [inside(gray(im), q) for im, q in zip(images, pts, strict=True)]
        )

    a, b = eligible(train, centers), eligible(valid, held)
    if not a.any() or not b.any():
        return None
    score, limit = novelty.fit(x, a, y, b)

    def predict(im, pts, data):
        values = np.where(inside(im, pts), score(data)[0], 0)
        j = values.argmax()
        if values[j] > limit:
            return novelty.ring(im.shape, 2 * pts[j, :2] / scale, (0, radius / scale))
        return None

    return predict


def surplus(image, prior, inventory, k):
    if inventory is None or not prior.any():
        return False
    batch = inventory.resize(image)[None]
    cal = inventory.calibration
    points = counts.scan(cal[0], batch, 6)
    if (points[0, :, 2] > cal[2]["threshold"]).sum() <= k:
        return False
    probs = cal[1](counts.patches(batch, points))
    all_parts, typed, _ = counts.masks(
        batch.shape[1:], points[0], probs[0], (None, None, None, 6, k), cal
    )
    specific = restore(typed, prior.shape)
    return (
        np.array_equal(prior, specific)
        and specific.sum() < restore(all_parts, prior.shape).sum()
    )


def inspect_rim(im, pts, data, model, k):
    net, gap, limits = model
    values = rim.supported(rim.measures(data), rim.rim_scores(net, data), k)[0]
    ratios = values / np.maximum(limits, 1e-6)
    modes = np.flatnonzero(ratios.max(0) > 1)
    if not len(modes):
        return None
    mode = int(modes[0])
    j = ratios[:, mode].argmax()
    angles = rim.gap_scores(gap, data)[0, j]
    masks = rim.propose(im.shape, pts[j, :2] * 2, data[0, j], angles, mode)
    if masks is not None and (mode == 0 or masks[-1].any()):
        return masks[-1]
    return None


def fit_radial(train, valid, seed, inventory, *, compact=True):
    views = balance.radial_views(train, valid, gray_image, gray, with_centers=True)
    if views is None:
        return None
    k, scale, margin, norm, _, sample, training, validation = views
    x, y = training[1], validation[1]
    model = balance.fit(x, y, k, seed)
    support = (
        Support.fit(train, inventory, k) if compact and model is not None else None
    )
    edge = rim.fit(x, y, k, seed)
    unusual = fit_novelty(train, valid, training, validation, k, margin, scale)
    geometry = surround.geometry(train, gray_image, gray, radius_scale=2)
    strips = fit_strips(geometry, train, valid) if geometry is not None else None

    def predict(image, prior):
        raw = gray(image)
        im = norm(raw)
        pts, data = sample([gray_image(image)], [raw])
        q = pts[0]
        if strips is not None and not prior.any():
            first, second = strips[0](image)
            if first is not None:
                prior = first
        else:
            second = None
        if model is not None:
            p, t, limits = model
            mode, mask = balance.inspect(
                im,
                q,
                data[0],
                balance.presence(p, data)[0],
                balance.identity(t, balance.features(data))[0],
                balance.power(data)[0],
                k,
                limits,
                margin * scale,
            )
            replacement = (
                support.propose(image)
                if support is not None and mode == "normal" and prior.any()
                else None
            )
            if replacement is not None:
                prior = replacement
            elif (
                mode == "texture"
                or (mode == "conflict" and not prior.any())
                or (mode in ("normal", "extra") and surplus(image, prior, inventory, k))
            ):
                prior = restore(mask, raw.shape)
        if not prior.any() and second is not None:
            prior = second
        repair = inspect_rim(im, q, data, edge, k)
        if repair is not None:
            prior = restore(repair, raw.shape)
        if (
            not prior.any()
            and strips is not None
            and (mask := strips[1](raw)) is not None
        ):
            prior = mask
        if (
            not prior.any()
            and unusual is not None
            and (mask := unusual(raw, q, data)) is not None
        ):
            prior = mask
        return prior

    return predict
