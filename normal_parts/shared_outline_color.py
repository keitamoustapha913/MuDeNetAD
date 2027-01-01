"""Recover fragments using the leading direction of healthy color variation."""

import cv2 as cv
import numpy as np


def population(train):
    for image in train[::4]:
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        _, fg = cv.threshold(cv.GaussianBlur(gray, (5, 5), 1), 0, 1, cv.THRESH_OTSU)
        fg = cv.morphologyEx(fg, cv.MORPH_CLOSE, np.ones((5, 5), "B"))
        for c in cv.findContours(fg, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
            area = cv.contourArea(c)
            if (
                area < gray.size * 0.002
                or area > gray.size * 0.05
                or area < cv.contourArea(cv.convexHull(c)) * 0.65
            ):
                continue
            x, y, w, h = cv.boundingRect(c)
            mask = cv.drawContours(
                np.zeros((h, w), "B"), [c - np.int32([x, y])], 0, 1, -1
            )
            yield [area, *cv.mean(image[y : y + h, x : x + w], mask)[:3]]


class FragmentColor:
    @classmethod
    def learn(cls, train):
        stats = np.array(list(population(train)))
        if len(stats) < 8:
            return None
        z = stats[:, 1:]
        z = z - z.mean(1, keepdims=True)
        values, axes = np.linalg.eigh(np.cov(z.T))
        if values[-1] <= 1e-6:
            return None
        vec = axes[:, -1]
        if np.median(z @ vec) > 0:
            vec = -vec
        self = cls()
        self.vec = vec.astype("f")
        self.low = stats[:, 0].min()
        self.typ = np.median(stats[:, 0])
        self.width = round(np.sqrt(self.typ))
        self.peak = (z @ vec).max()
        self.limit = np.percentile(z @ vec, 99)
        if self.limit <= 0 or self.width < 5:
            return None
        return self

    def refine(self, im, m, *, percentile_scale=1):
        if not 0 < m.sum() < m.size * 0.1:
            return m
        n, l, st, _ = cv.connectedComponentsWithStats(m.astype("B"))
        top = 1 + st[1:, 4].argmax()
        size = st[top, 4]
        if size >= self.typ or (size >= self.low and n == 2):
            return m
        a = l == top
        width = self.width
        f = cv.blur(im.astype("f") @ self.vec, (width // 5,) * 2)
        if f[a].mean() <= self.peak:
            return m
        d = cv.distanceTransform((~a).astype("B"), cv.DIST_L2, 5)
        region = (f > percentile_scale * self.limit) & (d < width)
        labels = cv.connectedComponents(region.astype("B"))[1]
        core = np.isin(labels, np.unique(labels[a & region])) | a
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (width // 3 | 1,) * 2)
        return cv.morphologyEx(core.astype("B"), cv.MORPH_CLOSE, kernel).astype(bool)


class OutlineReview:
    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_flex import FlexReview

        prior = FlexReview.learn(train, valid, seed)
        return cls(
            prior, FragmentColor.learn(train) if prior.model is not None else None
        )

    def predict(self, image):
        prior = self.prior.predict(image)
        return self.model.refine(image, prior) if self.model is not None else prior
