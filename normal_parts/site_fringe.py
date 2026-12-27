"""Estimate damage around automatically discovered recurring detail."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .site_glyph import Reference, glyph_feature, glyph_loc, response

PAD = 20


def crop(im, ref):
    score, _, m = glyph_loc(glyph_feature(im), ref.kernel, ref.xy)
    m[:, 2] -= m[:, :2] @ np.array([PAD, PAD])
    h, w = ref.kernel.shape
    patch = cv.warpAffine(
        im, m, (w + 2 * PAD, h + 2 * PAD), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
    )
    return score, patch, m


def residual(bounds, c):
    low, high = bounds
    return np.maximum(np.maximum(low - c, c - high), 0).max(2)


def features(field, base, limit):
    x = field / limit
    return np.dstack(
        [
            x,
            base / limit,
            cv.dilate(x, np.ones((3, 3), "B")),
            *[cv.blur(x, (w, w)) for w in (3, 7, 13, 21)],
        ]
    )


def connected(mask, peak, limit):
    labels = cv.connectedComponents(np.uint8(mask))[1]
    sel = np.unique(labels[peak > limit])
    return np.isin(labels, sel[sel != 0])


@dataclass
class Margin:
    ref: Reference
    bounds: tuple
    base: np.ndarray
    limit: float
    patches: np.ndarray

    @classmethod
    def fit(cls, train, val):
        ref = Reference.learn(train, val)
        if ref is None:
            return None
        patches = np.stack([crop(im, ref)[1] for group in (train, val) for im in group])
        n = len(train)
        lo, hi = np.percentile(patches[:n], [1, 99], axis=0).astype("f")
        kernel = np.ones((3, 3), "B")
        bounds = cv.erode(lo, kernel), cv.dilate(hi, kernel)
        peaks = np.stack([cv.blur(residual(bounds, c), (5, 5)) for c in patches])
        base = cv.dilate(peaks[:n].max(0), np.ones((5, 5), "B"))
        limit = max(1.0, float((peaks[n:] - base).max()))
        return cls(ref, bounds, base, limit, patches[:n:3].copy())

    def examples(self, boundary=True):
        rng = np.random.default_rng(42)
        pos, neg = [], []
        for c in self.patches:
            h, w = c.shape[:2]
            mask = np.zeros((h, w), "B")
            cv.ellipse(
                mask,
                (int(rng.integers(w)), int(rng.integers(h))),
                tuple(map(int, rng.integers(4, 23, 2))),
                float(rng.uniform(0, 180)),
                0,
                360,
                1,
                -1,
            )
            alpha = cv.GaussianBlur(mask.astype("f"), (9, 9), rng.uniform(0.5, 3))[
                :, :, None
            ]
            mixed = c * (1 - alpha) + rng.uniform(0, 255, 3) * alpha
            field = residual(self.bounds, mixed.astype("f"))
            x = features(field, self.base, self.limit)
            pos.append(x[mask > 0])
            neg.append(x[mask == 0][::10])
            if boundary:
                ring = cv.dilate(mask, np.ones((9, 9), "B")) > mask
                neg.append(x[ring])
        return np.vstack(pos), np.vstack(neg)

    def options(self, im, models):
        score, c, m = crop(im, self.ref)
        if score < self.ref.cutoff:
            return {}
        field = residual(self.bounds, c)
        peak = cv.blur(field, (5, 5)) - self.base
        peak[PAD:-PAD, PAD:-PAD] = -np.inf
        if peak.max() <= self.limit:
            return {}
        support = cv.morphologyEx(
            np.uint8(field > self.limit / 4), cv.MORPH_CLOSE, np.ones((7, 7), "B")
        )
        fixed = cv.dilate(
            np.uint8(connected(support, peak, self.limit)), np.ones((3, 3), "B")
        )
        candidates = {"loose": fixed}
        if peak.max() > 2 * self.limit:
            candidates["fixed"] = fixed
            x = features(field, self.base, self.limit)
            for tag, net in models.items():
                candidates[tag] = connected(response(x, net) > 0.5, peak, self.limit)
        return {
            k: cv.warpAffine(np.float32(v), m, im.shape[1::-1]) > 0.5
            for k, v in candidates.items()
            if v.any()
        }
