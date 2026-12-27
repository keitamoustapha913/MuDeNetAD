"""Learn normal periodic texture and inspect material outside expected objects."""

import cv2 as cv
import numpy as np

from .motif_space import gray


def interior(mask, r):
    return cv.erode(np.uint8(mask), np.ones((2 * r + 1, 2 * r + 1), "uint8")) > 0


def largest(mask):
    n, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(mask))
    if n == 1:
        return mask
    return labels == 1 + stats[1:, 4].argmax()


def frequency(space, train):
    half = round(space.lengths.min() * 0.35)
    radius = round(space.width * 0.4)
    if half < 3:
        return None
    t = np.arange(-half, half)
    y = np.arange(-radius, radius + 1)
    samples = []
    for im in train[::4]:
        _, parts = space.extract(im)
        for _, length, width, c, v, _ in parts[: space.count]:
            if (
                abs(length - space.lengths).min() > space.width * 0.6
                or width > space.width * 3
            ):
                continue
            coords = c + t[None, :, None] * v + y[:, None, None] * (v[::-1] * [1, -1])
            samples.append(
                cv.remap(gray(im), coords.astype("f"), None, cv.INTER_LINEAR)
            )
    if not samples:
        return None
    x = np.stack(samples)
    power = np.abs(np.fft.rfft(x, axis=2)).mean((0, 1))
    ratio = 2 * power[1:-1] / (power[:-2] + power[2:] + 1e-6)
    i = 1 + int(ratio.argmax())
    return len(t) / i if ratio.max() > 1.5 else None


def kernels(period, n=12):
    size = round(period)
    y, x = np.mgrid[-size : size + 1, -size : size + 1]
    for theta in np.arange(n) * np.pi / n:
        a = x * np.cos(theta) + y * np.sin(theta)
        z = np.exp(-(x * x + y * y) / (period**2))
        wave = z * np.exp(2j * np.pi * a / period)
        wave -= wave.mean()
        yield (wave.real / z.sum()).astype("f"), (wave.imag / z.sum()).astype("f")


def shafts(im, space, filters):
    g = gray(im).astype("f")
    response = np.stack(
        [cv.magnitude(cv.filter2D(g, -1, a), cv.filter2D(g, -1, b)) for a, b in filters]
    )
    scale = cv.blur(g * g, (13, 13)) - cv.blur(g, (13, 13)) ** 2
    response /= np.sqrt(scale.clip(0) + 100)
    angle = response.argmax(0)
    peak = response.max(0)
    m = np.zeros(g.shape, "uint8")
    for x, y, _ in space.search.locate(im)[:-1]:
        cv.circle(m, (round(x), round(y)), round(space.radius * 1.7), 1, -1)
    allowed = interior(space.area, space.radius // 2) & (m == 0)
    for _ in range(space.count):
        best = 0
        for i in range(len(filters)):
            theta = i * np.pi / len(filters)
            axis = np.array([np.cos(theta), np.sin(theta)])
            w = allowed & (
                np.minimum(abs(angle - i), len(filters) - abs(angle - i)) <= 1
            )
            u = peak * w * (g > space.avg + space.cut * 0.5)
            ker = np.zeros((31, 31), "f")
            cv.line(
                ker,
                tuple(np.rint(15 - axis * 13).astype(int)),
                tuple(np.rint(15 + axis * 13).astype(int)),
                1,
                5,
            )
            score = cv.filter2D(u[::2, ::2].astype("f"), -1, ker / ker.sum())
            _, q, _, pt = cv.minMaxLoc(score)
            if q > best:
                best = q
                top = i, 2 * np.array(pt), axis, u
        if not best:
            break
        i, c, v, u = top
        y, x = np.nonzero(u > best * 0.5)
        points = np.stack([x, y], 1) - c
        ok = abs(points @ (v[::-1] * [1, -1])) < space.width
        if ok.sum() < 5:
            break
        points = points[ok & (np.abs(points @ v) < space.lengths.max() * 0.65)]
        if len(points) < 5:
            break
        v = cv.fitLine(points.astype("f"), cv.DIST_HUBER, 0, 0.01, 0.01).ravel()[:2]
        side = v[::-1] * [1, -1]
        c = c + side * np.median(points @ side)
        t = points @ v
        lo, hi = np.percentile(t, [1, 99])
        a = c + v * (lo - space.width * 2.1)
        b = c + v * (hi + space.width * 2.1)
        cv.line(
            m,
            tuple(np.rint(a).astype(int)),
            tuple(np.rint(b).astype(int)),
            2,
            round(space.width * 2.1),
        )
        allowed &= m == 0
    return m


def foreign(d, im, filters):
    m = shafts(im, d.space, filters)
    g = gray(im).astype("f")
    residual = (m == 0) & d.core
    texture = cv.blur(abs(g - cv.blur(g, (7, 7))), (5, 5))
    result = {}
    for key, source in [
        ("fine", texture > 7),
        ("bright", g > d.space.avg + d.space.cut),
    ]:
        mask = residual & source
        mask = cv.morphologyEx(np.uint8(mask), cv.MORPH_CLOSE, np.ones((9, 9), "uint8"))
        result[key] = largest(mask > 0)
    return result


def choose(limits, sizes, mode="both"):
    if mode in ("both", "bright") and sizes["bright"] > limits["bright"]:
        return "bright"
    if mode in ("both", "fine") and sizes["fine"] > 1.5 * limits["fine"]:
        return "fine"
    return None


class Remnant:
    @classmethod
    def learn(cls, space, train, val):
        if space is None or not val:
            return None
        period = frequency(space, train)
        if period is None:
            return None
        return cls(space, period, val)

    def __init__(self, space, period, val):
        self.space = space
        self.core = interior(space.area, space.radius)
        self.filters = list(kernels(period))
        self.limits = {"bright": 0, "fine": 0}
        for im in val:
            for key, mask in self.options(im).items():
                self.limits[key] = max(self.limits[key], int(mask.sum()))

    def options(self, im):
        return foreign(self, im, self.filters)

    def predict(self, im, prior_mask):
        opts = self.options(im)
        return opts.get(
            choose(self.limits, {k: int(v.sum()) for k, v in opts.items()}), prior_mask
        )
