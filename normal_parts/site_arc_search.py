"""Look for overlooked fragments with support from multiple visible edges."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.special import expit

from .site_arc_gap import outline, polar, predict_angles
from .site_partial_component import broad_warning, candidates


def peak(im, radii, known, boundary):
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    grad = np.stack(
        [cv.Sobel(gray, cv.CV_32F, int(i == 0), int(i == 1)) for i in range(2)], -1
    )
    mag = np.linalg.norm(grad, axis=2)
    y, x = np.where(mag > 80)
    u = grad[y, x] / mag[y, x, None]
    votes = np.zeros_like(gray, "f")
    points = np.stack((x, y), 1)
    for sign, r in [(-1, radii[0]), (1, radii[1])]:
        c = np.rint(points + u * sign * r).astype(int)
        ok = (c >= 0).all(1) & (c[:, 0] < gray.shape[1]) & (c[:, 1] < gray.shape[0])
        np.add.at(votes, (c[ok, 1], c[ok, 0]), np.minimum(400, mag[y[ok], x[ok]]) / 400)
    votes = cv.GaussianBlur(votes, (11, 11), 2)
    for point in known:
        cv.circle(votes, tuple(point.astype(int)), int(1.5 * radii[1]), 0.0, -1)
    votes[~boundary] = 0
    _, value, _, point = cv.minMaxLoc(votes)
    return value, np.array(point)


def evidence(im, known, model, arc):
    strength, point = peak(im, arc.radii, known, model.boundary)
    profiles = polar(im, point[None], len(model.pattern))[None]
    logits = predict_angles(arc.net, profiles)[0, 0]
    return strength * float(expit(logits.max())), point, logits


@dataclass
class ArcSearch:
    limit: float

    @classmethod
    def learn(cls, model, arc, validation):
        limits = []
        for im in validation:
            rows, _ = candidates(model, [im])
            known = rows[0, rows[0, :, 0] > model.population.cutoff, 1:]
            score, _, _ = evidence(im, known, model, arc)
            limits.append(score)
        return cls(max(limits))

    def predict(self, model, arc, image, prior):
        if not broad_warning(model, prior):
            return prior
        rows, _ = candidates(model, [image])
        known = rows[0, rows[0, :, 0] > model.population.cutoff, 1:]
        if len(known) >= model.population.count:
            return prior
        score, point, logits = evidence(image, known, model, arc)
        if score <= self.limit:
            return prior
        mask = outline(prior.shape, point, logits, arc.radii)
        return mask if mask.any() else prior
