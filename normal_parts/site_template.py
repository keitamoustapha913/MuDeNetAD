"""Align recurring support faces and learn their appearance in local coordinates."""

import cv2 as cv
import numpy as np

from .bridge import Bridge
from .constellation import chroma
from .site_support import boxes


def patches(im, model):
    im = model.orient(im)
    rects = boxes(im, model.cut)
    if len(rects) != 2:
        return []
    out = []
    for j, (cx, cy, w, h, ang) in enumerate(rects):
        label = np.abs(model.heights + model.pitch / 2 - h).argmin()
        height = model.heights[label]
        margin = model.pitch
        width = round(model.depth + 2 * margin)
        rows = round(height + 2 * margin)
        a = np.array(
            [
                [1 - 2 * j, 0, cx - (1 - 2 * j) * (width - 1) / 2],
                [0, 1, cy - (rows - 1) / 2],
            ],
            "f",
        )
        patch = cv.warpAffine(
            im, a, (width, rows), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
        )
        out.append((label, patch, a))
    return out


def signal(p, channel):
    return cv.GaussianBlur(p[:, :, channel].astype("f"), (11, 11), 3)


def align(template, patch, channel):
    mat = np.eye(2, 3, dtype="f")
    try:
        quality, mat = cv.findTransformECC(
            template,
            signal(patch, channel),
            mat,
            cv.MOTION_EUCLIDEAN,
            (cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 25, 0.0001),
        )
    except cv.error:
        return None
    if quality < 0.5:
        return None
    return cv.warpAffine(
        patch, mat, patch.shape[1::-1], flags=cv.WARP_INVERSE_MAP | cv.INTER_LINEAR
    ), mat


def learn(train, val, seed):
    model = Bridge.learn(train, val, seed)
    if model is None:
        return None
    banks = [[] for _ in model.heights]
    for im in train:
        for i, p, _ in patches(im, model):
            banks[i].append(p)
    profiles = []
    for bank in banks:
        if len(bank) < 10:
            return None
        typical = np.median(bank, 0).astype("uint8")
        channel = int(typical.mean((0, 1)).argmax())
        ref = signal(typical, channel)
        matches = [q[0] for p in bank if (q := align(ref, p, channel)) is not None]
        if len(matches) < 0.9 * len(bank):
            return None
        x = np.stack([cv.blur(p, (5, 5)) for p in matches]).astype("f")
        center = np.median(x, 0).astype("f")
        dev = np.percentile(np.abs(x - center), 90, axis=0).clip(12).astype("f")
        profiles.append((ref, center, dev, channel))
    return model, profiles


def fields(p, center, dev):
    d = np.abs(cv.blur(p, (5, 5)).astype("f") - center)
    dist = np.mean(d / dev, axis=2)
    raw = np.mean(d, axis=2)
    expected = chroma(center)
    missing = (expected - chroma(cv.blur(p, (5, 5)).astype("f"))).clip(0)
    return np.stack([cv.blur(x, (13, 13)) for x in (dist, raw, missing)])


def analyze(fit, im):
    model, profiles = fit
    results = []
    for i, p, a in patches(im, model):
        ref, center, dev, channel = profiles[i]
        rec = align(ref, p, channel)
        if rec is None:
            continue
        aligned, m = rec
        f = fields(aligned, center, dev)
        h, w = f.shape[1:]
        y, x = np.ogrid[:h, :w]
        roi = (abs(y - h / 2) < model.heights[i] / 2 + model.pitch / 5) & (
            abs(x - w / 2) < model.depth / 2
        )
        f *= roi
        results.append((i, f, a @ np.vstack([m, [0, 0, 1]])))
    return results


def calibrate(fit, val):
    peaks = [f.max((1, 2)) for im in val for _, f, _ in analyze(fit, im)]
    if len(peaks) < 1.8 * len(val):
        return None
    return np.max(peaks, 0).clip(0.01)


def slot(model, i, center, f):
    h, w = f.shape[1:]
    y, x = np.ogrid[:h, :w]
    height = model.heights[i]
    n = len(model.pairs[i])
    pitch = height / n
    expected = chroma(center)
    profile = expected.mean(0)
    cols = np.flatnonzero(profile > 0.3 * profile.max())
    if not len(cols):
        return np.zeros((h, w), bool), 0.0, 0.0
    left, right = cols.min(), cols.max()
    masks = []
    ratios = []
    for j in range(n):
        m = (
            (abs(y - (h / 2 - height / 2 + pitch * (0.5 + j))) <= pitch / 2)
            & (x >= left)
            & (x <= right)
        )
        masks.append(m)
        ratios.append(float(f[2][m].mean() / expected[m].mean().clip(1)))
    order = np.argsort(ratios)
    return masks[order[-1]], ratios[order[-1]], ratios[order[-2]] if n > 1 else 0.0


def proposal(fit, limits, image):
    model, profiles = fit
    views = analyze(fit, image)
    if len(views) != 2:
        return None
    i, f, m = max(views, key=lambda r: r[1][0].max())
    ratios = f.max((1, 2)) / limits
    if ratios[0] < 0.7:
        return None
    mask, loss, other = slot(model, i, profiles[i][1], f)
    masks = [mask]
    for cut in (0.25, 0.4, 0.55):
        z = f[0] > cut * f[0].max()
        _, labels = cv.connectedComponents(z.astype("uint8"))
        masks.append(labels == labels.ravel()[f[0].argmax()])
    h, w = mask.shape
    y, x = np.ogrid[:h, :w]
    height = model.heights[i]
    depth = model.depth
    pitch = height / len(model.pairs[i])
    a, b = np.nonzero(mask)
    if not len(a):
        return None
    masks.append(
        (abs(y - a.mean()) <= pitch / 2)
        & (x >= b.min() - pitch * 0.25)
        & (x <= b.max())
    )
    masks.append(
        (abs(y - h / 2) < height / 2 + pitch * 0.25) & (abs(x - w / 2) < depth / 2)
    )
    center = profiles[i][1]
    brightness = center[:, :, profiles[i][3]]
    for cut in (0.5, 0.75, 1.0):
        foreground = (brightness > cut * model.cut).astype("uint8")
        fg = cv.morphologyEx(foreground, cv.MORPH_CLOSE, np.ones((9, 9), "uint8"))
        _, labels = cv.connectedComponents(fg)
        masks.append(
            (labels != 0)
            & (labels == labels[h // 2, w // 2])
            & (abs(y - h / 2) < height / 2 + pitch * 0.4)
            & (abs(x - w / 2) < depth * 0.55)
        )
    result = []
    for z in masks:
        out = (
            cv.warpAffine(
                z.astype("f"), m, image.shape[:2] if model.axis else image.shape[1::-1]
            )
            > 0.5
        )
        result.append(out.T if model.axis else out)
    return [*ratios.astype(float).tolist(), loss, other], result


def select(scores, prior, area, method="full"):
    peak, raw, color, loss, other = scores
    if peak <= 1:
        return None
    if prior > area:
        if other <= 0.4 or method in ("slot", "local"):
            return None
        return {"rectangle": 5, "loose": 6, "tight": 8}.get(method, 7)
    if loss > 0.4 and loss - other > 1 / 3:
        return 0 if method == "narrow" else 4
    if method == "slot" or (
        method != "unprotected" and (raw > 1 or (prior > area / 3 and color < 1))
    ):
        return None
    return 2 if method == "compact" else 1


def inspect(train, val, photos, prior, seed):
    fit = learn(train, val, int(seed))
    limits = calibrate(fit, val) if fit is not None else None
    if limits is None:
        yield from prior
        return
    area = fit[0].depth * min(fit[0].heights)
    for im, old in zip(photos, prior, strict=True):
        rec = proposal(fit, limits, im)
        if rec is None:
            yield old
            continue
        scores, masks = rec
        j = select(scores, int(old.sum()), area)
        yield old if j is None or not masks[j].any() else masks[j]
