"""Align recurring foreground silhouettes and measure missing or extra material."""

import cv2 as cv
import numpy as np

from .constellation import chroma


def components(im, cut):
    fg = chroma(im) > cut
    _, labels, stats, centers = cv.connectedComponentsWithStats(fg.astype("uint8"))
    return labels, stats[1:], centers[1:]


def template(train, count):
    cut = float(
        np.median([cv.threshold(chroma(im), 0, 1, cv.THRESH_OTSU)[0] for im in train])
    )
    sizes = []
    for im in train:
        sizes.extend(sorted(components(im, cut)[1][:, 4], reverse=True)[:count])
    size = float(np.median(sizes))
    radius = round(np.sqrt(size) * 2.8)
    y, x = np.mgrid[-radius : radius + 1, -radius : radius + 1].astype("f")
    views = []
    for im in train[::4]:
        labels, stats, centers = components(im, cut)
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        for i, (l, t, w, h, area) in enumerate(stats):
            if not 0.9 * size < area < 1.1 * size:
                continue
            u, v = np.where(labels[t : t + h, l : l + w] == i + 1)
            _, axes = np.linalg.eigh(np.cov(v, u))
            a, b = axes[:, -1]
            cx, cy = centers[i]
            mat = np.array(
                [[a, -b, cx - radius * (a - b)], [b, a, cy - radius * (b + a)]]
            )
            patch = cv.warpAffine(
                gray, mat, x.shape, flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
            )
            obj = cv.warpAffine(
                np.uint8(labels == i + 1),
                mat,
                x.shape,
                flags=cv.INTER_NEAREST | cv.WARP_INVERSE_MAP,
            )
            strip = patch[abs(y) <= 2].reshape(5, -1)
            end = round(radius * 0.55)
            if np.median(strip[:, :end]) > np.median(strip[:, -end:]):
                obj = obj[::-1, ::-1]
                patch = patch[::-1, ::-1]
            views.append(np.stack([obj, patch]))
    if not views:
        return None
    fg, gray = np.median(views, axis=0)
    return cut, size, fg > 0.5, gray


def library(mask, gray):
    r = len(mask) // 2
    n = max(1, round(r * 0.42))
    core = mask[r - n : r + n + 1, r - n : r + n + 1].astype("f")
    projection = np.uint8(
        (gray > np.median(gray) + 0.15 * (np.median(gray[mask]) - np.median(gray)))
        & ~mask
    )
    _, l, s, _ = cv.connectedComponentsWithStats(projection)
    extra = (l == s[1:, 4].argmax() + 1) if len(s) > 1 else np.zeros_like(mask)
    return [
        (
            cv.warpAffine(core, cv.getRotationMatrix2D((n, n), i, 1), core.shape),
            cv.warpAffine(
                extra.astype("f"), cv.getRotationMatrix2D((r, r), i, 1), extra.shape
            ),
        )
        for i in range(0, 360, 5)
    ]


def align(im, observed, center, bank):
    r = len(bank[0][1]) // 2
    n = len(bank[0][0]) // 2
    cx, cy = np.rint(center).astype(int)
    pad = r + n

    def crop(z):
        return np.pad(z, pad)[cy : cy + 2 * pad + 1, cx : cx + 2 * pad + 1].astype("f")

    visible = crop(observed)
    gray = crop(cv.cvtColor(im, cv.COLOR_BGR2GRAY))
    bright = np.clip((gray - np.median(gray)) / 70, 0, 1)
    ridge = bright - cv.blur(bright, (11, 11))
    target = visible[r - n : r + 3 * n + 1, r - n : r + 3 * n + 1]
    fits = []
    for core, ext in bank:
        overlap = cv.matchTemplate(target, core, cv.TM_CCORR)
        _, score, _, (x, y) = cv.minMaxLoc(overlap)
        nearby = bright[y : y + 2 * r + 1, x : x + 2 * r + 1]
        evidence = float((nearby * ext).sum() / ext.sum().clip(1))
        thin_score = float(
            (ridge[y : y + 2 * r + 1, x : x + 2 * r + 1] * ext).sum()
            / ext.sum().clip(1)
        )
        fits.append((score, evidence, x, y, thin_score))

    def render(weight, refine=False):
        j = max(
            range(len(fits)),
            key=lambda i: fits[i][0] + weight * (fits[i][4] if refine else fits[i][1]),
        )
        _, strength, x, y, _ = fits[j]
        core, ext = bank[j]
        z = np.zeros_like(visible)
        z[y + r - n : y + r + n + 1, x + r - n : x + r + n + 1] = core
        thin = np.zeros_like(z)
        thin[y : y + 2 * r + 1, x : x + 2 * r + 1] = ext

        def paste(field):
            out = np.zeros((im.shape[0] + 2 * pad, im.shape[1] + 2 * pad), bool)
            out[cy : cy + len(z), cx : cx + len(z)] = field
            return out[pad:-pad, pad:-pad]

        lost = (z > 0.35) & (visible == 0)
        if refine:
            if fits[j][4] < 0.16:
                ey, ex = np.where(ext > 0.25)
                if (
                    len(ex)
                    and (ex.mean() - r) * (x - n) + (ey.mean() - r) * (y - n) < 0
                ):
                    thin.fill(0)
                    thin[y : y + 2 * r + 1, x : x + 2 * r + 1] = ext[::-1, ::-1]
                lost |= thin > 0.25
            return paste(lost), paste((visible > 0) & (z < 0.35))
        return paste(lost), paste(lost | ((thin > 0.25) & (strength < 0.35)))

    return (
        render(0) + render(observed.sum() * 0.15) + render(observed.sum() * 0.4, True)
    )


def density(mask):
    y, x = np.where(mask)
    if not len(y):
        return 0.0
    w, h = cv.minAreaRect(np.float32(np.column_stack([x, y])))[1]
    return len(y) / ((w + 1) * (h + 1))


def compactness(im, cut, size):
    labels, stats, _ = components(im, cut)
    return max(
        (
            density(labels[t : t + h, l : l + w] == i + 1)
            for i, (l, t, w, h, area) in enumerate(stats)
            if area > 0.5 * size
        ),
        default=0.0,
    )


def learn(train, val, count):
    t = template(train, count)
    if t is None:
        return None
    cut, size, mask, gray = t
    rows = [sorted(components(im, cut)[1][:, 4], reverse=True) for im in val]
    if min(map(len, rows)) < count:
        return None
    minimum = min(v[count - 1] for v in rows)
    if minimum < 0.6 * size:
        return None
    return (
        cut,
        size,
        count,
        minimum,
        library(mask, gray),
        max(compactness(im, cut, size) for im in val),
    )


def predict(model, im):
    cut, size, count, minimum, bank, limit = model
    labels, stats, centers = components(im, cut)
    ids = np.flatnonzero(stats[:, 4] > 0.25 * size)
    if len(ids) == count + 1:
        compact = [i for i in ids if density(labels == i + 1) > limit * 1.1]
        if len(compact) == 1:
            return "extra", [labels == compact[0] + 1] * 5
    if len(ids) != count:
        return None
    large = ids[stats[ids, 4] > 1.5 * size]
    if len(large) == 1:
        i = large[0]
        leftover = align(im, labels == i + 1, centers[i], bank)[-1]
        _, lab, s, _ = cv.connectedComponentsWithStats(leftover.astype("uint8"))
        if len(s) > 1:
            residual = lab == 1 + s[1:, 4].argmax()
            if residual.sum() > 0.5 * size and density(residual) > 1.1 * limit:
                return "joined", [residual] * 5
        return None
    small = ids[stats[ids, 4] < minimum]
    if len(small) != 1 or stats[ids, 4].max() > 1.5 * size:
        return None
    i = small[0]
    return "partial", align(im, labels == i + 1, centers[i], bank)[:5]


def inspect(train, val, photos, prior):
    from .site_route import discover_route

    mode, pop, _ = discover_route(train, val)
    model = learn(train, val, pop.count) if mode == "stationary" else None
    if model is None:
        yield from prior
        return
    for im, old in zip(photos, prior, strict=True):
        proposal = predict(model, im)
        yield old if proposal is None else proposal[1][4]
