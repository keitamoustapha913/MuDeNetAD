"""Align low-contrast warnings with the direction of local periodic texture."""

import cv2 as cv
import numpy as np

from . import mobile_pitch as pitch
from .mobile_counts import gray_image


def strength(train):
    """Estimate typical proportions and the lower tail of normal part contrast."""
    if not len(train):
        return None
    a = np.stack([gray_image(im) for im in train])
    spec0 = pitch.discover(a[:64])
    if spec0 is None or spec0[0] < 0.6:
        return None
    found = pitch.elongated(a, spec0)
    if found is None:
        return None
    level, _, pairs = found
    ratios = pitch.proportions(pitch.templates(a, pairs), level)
    vals = []
    for i, parts in pairs.items():
        g = cv.cvtColor(train[i], cv.COLOR_BGR2GRAY)
        for x, y, w, h, ang in parts:
            m = cv.fillConvexPoly(
                np.zeros_like(g),
                np.int32(cv.boxPoints(((2 * x, 2 * y), (2 * w, 2 * h), ang))),
                1,
            )
            vals.append(g[m > 0].std())
    if not vals or ratios is None or not np.isfinite(vals).all():
        return None
    return ratios, np.percentile(vals, 1)


def spec(im, m):
    """Find a dominant spatial frequency around the existing warning."""
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    y, x = np.where(m)
    cx, cy = int(x.mean()), int(y.mean())
    z = cv.getRectSubPix(g, (96, 96), (cx, cy))
    hp = z - cv.GaussianBlur(z, (0, 0), 1.6)
    a = np.hanning(96)
    amp = np.abs(np.fft.rfft2(np.clip(hp, -6, 6) * a[None, :] * a[:, None]))
    yy, xx = np.mgrid[-48:48, :49]
    yy = np.roll(yy, 48, axis=0)
    amp[np.hypot(xx, yy) < 10] = 0
    j = np.unravel_index(amp.argmax(), amp.shape)
    return int(xx[j]), int(yy[j]), float(g[m].std())


def along(im, m, x, y):
    """Rotate into frequency coordinates and measure local sinusoidal amplitude."""
    yy, xx = np.where(m)
    cx, cy = int(xx.mean()), int(yy.mean())
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    a, b = np.mgrid[-48:49, -96:97]
    u, v = np.array([x, y]) / np.hypot(x, y)
    coords = np.stack([cx + b * u - a * v, cy + b * v + a * u], -1).astype("f")
    z = cv.remap(g, coords, None, cv.INTER_LINEAR)
    hp = z - cv.GaussianBlur(z, (0, 0), 1.6)
    phase = 2 * np.pi * b * np.hypot(x, y) / 96
    f = np.abs(
        cv.blur(np.clip(hp, -6, 6) * np.cos(phase), (13, 7))
        + 1j * cv.blur(np.clip(hp, -6, 6) * np.sin(phase), (13, 7))
    )
    return coords, f


def stripstats(im, m, x, y, threshold):
    coords, f = along(im, m, x, y)
    a, b = np.mgrid[-48:49, -96:97]
    pix = cv.remap(m.astype("B"), coords, None, cv.INTER_NEAREST) > 0
    n, l = cv.connectedComponents((f > threshold).astype("B"))
    if n == 1:
        return
    if not (l[pix] > 0).any():
        return None
    j = 1 + np.bincount(l[pix], minlength=n)[1:].argmax()
    core = l == j
    return a, b, pix, core


def adjust(im, m, rat, limit, *, heads=True, threshold=1.3):
    if not 0 < m.sum() < m.size * 0.1:
        return m
    x, y, sd = spec(im, m)
    if sd > limit or (x == 0 and y == 0):
        return m
    item = stripstats(im, m, x, y, threshold)
    if not item:
        return m
    a, b, pix, c = item
    start, end = np.percentile(b[c], [2, 98])
    lower, upper = np.percentile(a[c], [2, 98])
    if (
        end - start < 2 * (upper - lower)
        or (c & pix).sum() < rat[2] ** 2
        or c.sum() < rat[2] ** 2 * 3
    ):
        return m
    if start < -90 or end > 90:
        return m
    mid = (lower + upper) / 2
    width = upper - lower + 4
    yy, xx = np.where(m)
    u, v = np.array([x, y]) / np.hypot(x, y)
    Y, X = np.ogrid[: m.shape[0], : m.shape[1]]
    A = (Y - int(yy.mean())) * u - (X - int(xx.mean())) * v - mid
    B = (Y - int(yy.mean())) * v + (X - int(xx.mean())) * u
    mask = (abs(A) < width / 2) & (B >= start - 2) & (B <= end + 2)
    # A wider end is supported only when the prior extends beyond the texture.
    if heads:
        for side in (-1, 1):
            more = B * side
            hi = max(side * start, side * end)
            edge = more[m].max()
            if edge - hi > width:
                mask |= (more >= hi) & (more <= edge) & (abs(A) < rat[1] * width / 2)
    return mask


class StripeReview:
    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_opening import OpeningReview

        prior = OpeningReview.learn(train, valid, seed)
        return cls(prior, strength(train) if prior.model is not None else None)

    def predict(self, image):
        prior = self.prior.predict(image)
        return adjust(image, prior, *self.model) if self.model is not None else prior


def options(im, m, model):
    return {
        "any": adjust(im, m, model[0], np.inf),
        "body": adjust(im, m, *model, heads=False),
        "low": adjust(im, m, *model, threshold=1.2),
        "high": adjust(im, m, *model, threshold=1.4),
        "selected": adjust(im, m, *model),
    }
