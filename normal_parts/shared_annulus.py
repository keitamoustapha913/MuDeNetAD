"""Measure repeated small openings inside a learned mobile enclosure."""

import cv2 as cv
import numpy as np

from .mobile_counts import discover, gray_image
from .mobile_spectrum import margins
from .mobile_surround import accessible
from .motif_space import gray


def peaks(im, roi, r):
    a = im.astype("f")
    y, x = np.mgrid[-r * 2 : r * 2 + 1, -r * 2 : r * 2 + 1]
    d = np.hypot(x, y) / r
    inner = d < 0.62
    ring = (d >= 0.8) & (d <= 1.2)
    outer = (d >= 1.4) & (d < 1.8)
    f = cv.filter2D(
        a,
        -1,
        (
            ring / ring.sum() - 0.5 * inner / inner.sum() - 0.5 * outer / outer.sum()
        ).astype("f"),
    )
    ys, xs = np.where(
        roi & (f > 10) & (f == cv.dilate(f, np.ones((r * 2 + 1, r * 2 + 1), "B")))
    )
    if not len(xs):
        return []
    angle = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    grid = (
        np.stack([np.cos(angle), np.sin(angle)], 1)
        * np.arange(0, 2 * r + 1)[:, None, None]
    )
    centers = np.stack([xs, ys], 1)
    z = cv.remap(
        a,
        (grid[None] + centers[:, None, None]).reshape(-1, len(angle), 2).astype("f"),
        None,
        cv.INTER_LINEAR,
    ).reshape(len(xs), -1, len(angle))
    mid = z[:, round(0.7 * r) : round(1.3 * r) + 1].max(1)
    contrast = mid - np.maximum(
        z[:, : round(0.6 * r)].mean(1), z[:, round(1.5 * r) :].mean(1)
    )
    return [
        (x, y, r, f[y, x], np.quantile(c, 0.25), np.mean(c.clip(0, 80)))
        for (x, y), c in zip(centers, contrast, strict=True)
    ]


def rank(im, roi, radius):
    rows = [
        row
        for r in range(round(radius * 0.45), round(radius * 0.9), 2)
        for row in peaks(im, roi, r)
    ]
    if not rows:
        return []
    a = np.array(rows)
    dist = np.linalg.norm(a[:, None, :2] - a[None, :, :2], axis=2)
    i, j = np.where(
        np.triu(
            (dist > radius * 2)
            & (dist < radius * 6)
            & (abs(a[:, None, 2] - a[None, :, 2]) <= 2)
        )
    )
    if not len(i):
        return []
    scores = np.minimum(a[i, 3:], a[j, 3:])
    equal = a[i, 2] == a[j, 2]
    strength = scores[:, 2] * np.maximum(scores[:, 1], 0) ** 0.5
    scores = np.column_stack([scores, equal * scores[:, 2], strength, equal * strength])
    return [
        (float(scores[k, t]), a[i[k], :3], a[j[k], :3])
        for t, k in enumerate(scores.argmax(0))
    ]


class Annulus:
    @classmethod
    def learn(cls, train, valid, seed):
        a = np.stack([gray_image(im) for im in train])
        spec = discover(a[:64])
        if spec is None or spec[0] < 0.6 or spec[1] != 1:
            return None
        self = cls()
        self.margin = margins(a, [gray(im) for im in train], spec, radius_scale=2)
        self.radius = 2 * spec[3]
        self.level = spec[2]
        if self.margin is None or self.radius < 6:
            return None
        self.limit = np.ones(6)
        for im in valid:
            for j, (score, _, _) in enumerate(self.observe(im)):
                self.limit[j] = max(self.limit[j], score)
        return self

    def observe(self, image):
        im = gray(image)
        return rank(im, accessible(im, self.margin), self.radius)

    def options(self, image):
        for j, (score, a, b) in enumerate(self.observe(image)):
            if score <= self.limit[j]:
                continue
            im = gray(image)
            dark = True
            for x, y, r in (a, b):
                h = int(r // 3)
                core = im[int(y) - h : int(y) + h + 1, int(x) - h : int(x) + h + 1]
                dark &= bool(core.size and core.mean() < self.level)
            for k, scale in enumerate((0.5, 0.6, 0.65, 0.7)):
                r = round(np.linalg.norm(a[:2] - b[:2]) * scale)
                m = np.zeros(image.shape[:2], "B")
                for pt in (a, b):
                    cv.circle(m, tuple(pt[:2].astype(int)), r, 1, -1)
                yield f"{j}_{k}", (score / self.limit[j], m > 0)
                if dark:
                    yield f"dark{j}_{k}", (score / self.limit[j], m > 0)


def select(prior, options, method="selected"):
    if method == "selected":
        method = "dark2_2"
        if options.get(method, (0, 0))[0] <= 1.01:
            return None
    if not prior and method in options:
        return method
    return None


class AnnulusReview:
    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_assortment import AssortmentReview
        from .shared_period import TextureReview

        prior = AssortmentReview.learn(train, valid, seed)
        stage = prior
        while stage is not None and not isinstance(stage, TextureReview):
            stage = getattr(stage, "prior", None)
        if stage is None or stage.model is None:
            return cls(prior, None)
        return cls(prior, Annulus.learn(train, valid, seed))

    def predict(self, image):
        prior = self.prior.predict(image)
        if self.model is None or prior.any():
            return prior
        options = dict(self.model.options(image))
        key = select(0, {k: (s, m.sum()) for k, (s, m) in options.items()})
        return prior if key is None else options[key][1]
