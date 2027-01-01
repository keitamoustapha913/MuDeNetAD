"""Restrict a mobile candidate to the observed range of healthy component centers."""

import cv2 as cv
import numpy as np

from context_novel import Novel


class Reach:
    def __init__(self, model, points):
        self.model = model
        self.hull = cv.convexHull(np.asarray(points, dtype="f").reshape(-1, 2))

    @classmethod
    def learn(cls, images):
        model = Novel.learn(images)
        if model is None:
            return None
        return cls(model, [model.search.locate(im)[:-1, :2] for im in images])

    def distance(self, mask):
        y, x = np.where(mask)
        if not len(x):
            return -np.inf
        return cv.pointPolygonTest(self.hull, (x.mean() + 0.5, y.mean() + 0.5), True)

    def calibrate(self, valid):
        self.limit = max(self.model.locate(im)[0] for im in valid)

    def refine(self, image, prior):
        if prior.any():
            return prior
        v, mask, _ = self.model.locate(image)
        return mask if v > self.limit and self.distance(mask) >= 0 else prior
