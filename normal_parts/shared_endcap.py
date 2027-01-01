"""Predict the appearance of an end from the visible shaft of a moving part."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import shared_residue as dense
from . import shared_roaming as roaming
from . import shared_shade as previous
from .shared_extras import native


def grid(length, width):
    """Compare a strip with both flanks at five-degree intervals."""
    angles = np.arange(36) * np.pi / 36
    axes = np.stack(
        [np.c_[np.cos(angles), np.sin(angles)], np.c_[-np.sin(angles), np.cos(angles)]],
        1,
    )
    side = int(np.ceil(np.hypot(length / 2, width) / 4))
    yy, xx = np.mgrid[-side : side + 1, -side : side + 1]
    u, v = (
        np.einsum("xyk,njk->nxyj", np.stack([xx, yy], -1), axes).transpose(3, 0, 1, 2)
        * 4
    )

    def norm(a):
        return a / np.maximum(a.sum((1, 2))[:, None, None], 1)

    core = (abs(u) < length / 2) & (abs(v) < width / 2)
    flank = (abs(u) < length / 2) & (abs(v) > width / 2 + 2) & (abs(v) < width)
    return axes, (norm(core) - norm(flank)).astype("f")


def peaks(xs, p, bank):
    axes, filters = bank
    feat = xs[0] + p[2] * 0.35
    score = np.stack([cv.filter2D(feat, -1, k) for k in filters])
    response = score.max(0)
    response[:12, :] = 0
    response[-12:, :] = 0
    response[:, :12] = 0
    response[:, -12:] = 0
    y, x = np.where(
        (response == cv.dilate(response, np.ones((13, 13), "B"))) & (response >= 0.775)
    )
    for j, i in zip(y, x, strict=True):
        yield np.array([i, j]) * 4 + 1.5, axes[score[:, j, i].argmax()]


@dataclass
class End:
    center: np.ndarray
    axes: np.ndarray
    appearance: np.ndarray
    contrast: float
    periodicity: float


def describe(q, axes, b, band):
    """Measure side texture and check whether ordinary shaft ridges continue."""
    detail = abs(b - cv.GaussianBlur(b, (0, 0), 1.2))

    def reduce(field):
        return cv.resize(field, (8, 10), interpolation=cv.INTER_AREA)

    feature = np.stack((reduce(b) / 100, reduce(detail) / 15))
    contrast = np.mean(detail[np.r_[:11, 38:49]]) / (b[11:38].std() + 10)
    z = b[16:33, :].mean(0)
    f = np.abs(np.fft.rfft((z - z.mean()) * np.hanning(32)))
    power = np.max(f[max(1, band - 1) : band + 3]) / (1 + np.linalg.norm(f))
    return End(q, axes, feature, float(contrast), float(power))


def extract(gray, lines, depth, points, width, length, band):
    """Sample each pose in a common frame aligned to the candidate tip."""
    sx = (length - width) / 82
    sy = width / 33
    for q, a in lines:
        if depth[tuple(np.rint(q).astype(int)[::-1])] < width:
            continue
        for sign in (-1, 1):
            u, v = sign * a
            xy = (
                q
                + np.arange(-92, 93)[:, None] * u * sx
                + np.arange(-24, 25)[:, None, None] * v * sy
            )
            g = cv.remap(gray, xy.astype("f"), None, cv.INTER_LINEAR).astype("f")
            step = cv.blur(g[19:30].mean(0)[:, None], (1, 9))[:, 0]
            ix = (step[52:72] - step[36:56]).argmax() + 44
            if step[ix + 8] - step[ix - 8] < 62:
                continue
            core = g[18:31, ix + 4 : ix + 32].mean(0)
            if (
                np.mean(abs(np.diff(core))) <= 5
                or np.mean(g[np.r_[6:12, 37:43], ix + 4 : ix + 24]) >= 110
            ):
                continue
            center = q + (ix + 98 - 92) * u * sx
            if np.min(np.linalg.norm(points - center, axis=1)) < width * 1.09:
                continue
            yield describe(
                center, np.stack([u * sx, v * sy]), g[:, ix + 82 : ix + 114], band
            )


def scores(row, ref):
    distance = np.min(np.mean((ref - row.appearance) ** 2, (1, 2, 3)))
    weighted = distance * row.contrast
    return np.array([distance, weighted, weighted * (1 - row.periodicity)])


def outline(shape, row):
    q = np.array([[-16, -24], [20, -24], [20, 24], [-16, 24]]) @ row.axes + row.center
    return cv.fillConvexPoly(np.zeros(shape, "B"), np.rint(q).astype("i"), 1) > 0


@dataclass
class Endcap:
    residue: dense.Residue
    bank: tuple
    reference: np.ndarray
    limits: np.ndarray

    @classmethod
    def learn(cls, residue, images, valid):
        if residue is None or not len(images) or not len(valid):
            return None
        model = residue.model
        length = min(model.lengths)
        if length <= model.width or not 1 <= residue.band <= 15:
            return None
        bank = grid(round((length - model.width) * 0.98), round(model.width * 0.6))

        def collect(data):
            return [r for im in data for r in candidates(im, residue, bank)]

        train = collect(images)
        held = collect(valid)
        if len(train) < 8 or not held:
            return None
        ref = np.stack([r.appearance for r in train])
        limits = 1.5 * np.max([scores(r, ref) for r in held], 0)
        return cls(residue, bank, ref, limits)

    def options(self, image, prior):
        result = dict.fromkeys(("prior", "distance", "contrast", "complete"), prior)
        rows = list(candidates(image, self.residue, self.bank))
        if not rows:
            return result
        evidence = np.stack([scores(r, self.reference) for r in rows])
        for k, key in enumerate(("distance", "contrast", "complete")):
            j = evidence[:, k].argmax()
            if evidence[j, k] <= self.limits[k]:
                continue
            mask = outline(prior.shape, rows[j])
            if not prior.any() or (prior & mask).sum() > 0.25 * mask.sum():
                result[key] = mask
        return result


def candidates(image, residue, bank):
    model = residue.model
    moving = model.model.types.moving
    _, centers = roaming.dense(moving.net, [roaming.thumb(image)], moving.template)
    points, _ = native(image, centers[0, : moving.count], len(moving.template))
    x = dense.channels(image)
    p = dense.predict_maps(residue.net, [x])[0]
    return extract(
        cv.cvtColor(image, cv.COLOR_BGR2GRAY),
        peaks(x, p, bank),
        residue.depth,
        points,
        model.width,
        min(model.lengths),
        round(residue.band),
    )


@dataclass
class Inspector:
    base: previous.Inspector
    endcap: Endcap | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        return cls(base, Endcap.learn(base.base.base.residue, images, valid))

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.endcap is None
            else self.endcap.options(image, prior)["complete"]
        )
