"""Find coherent color outside the expected inventory on a fixed layout."""

from dataclasses import dataclass
from itertools import chain

import cv2 as cv
import numpy as np

from .site_stable_mass import bins


def strongest(mask, count):
    n, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    keep = np.zeros(n, "B")
    keep[1 + np.argsort(-stats[1:, 4])[:count]] = 1
    return keep[labels]


def disk(radius):
    return cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2)


def color_measure(image, high, low):
    bright = image[..., high].astype("f")
    return (bright - image[..., low]) / (bright + 15)


def fit_color(mass, train):
    samples = train[::12, ::4, ::4]
    samples = samples.reshape(-1, samples.shape[2], 3)
    active = mass.weights[bins(samples)] >= mass.threshold
    if not active.any():
        return None
    typical = np.median(samples[active], axis=0)
    high, low = int(typical.argmax()), int(typical.argmin())
    values = color_measure(samples, high, low).clip(0, 1)
    cut, _ = cv.threshold(np.uint8(values * 255), 0, 1, cv.THRESH_OTSU)
    if cut <= 0:
        return None
    return high, low, cut / 255


def core(material, count, field, cut):
    # Join split pieces of known objects before testing the space between them.
    closed = cv.morphologyEx(material, cv.MORPH_CLOSE, np.ones((5, 5), "B"))
    covered = cv.dilate(strongest(closed, count), disk(6))
    unusual = ((field > cut) & (covered == 0)).astype("B")
    regions = cv.morphologyEx(unusual, cv.MORPH_CLOSE, disk(1))
    regions = cv.morphologyEx(regions, cv.MORPH_CLOSE, np.ones((5, 5), "B"))
    n, labels = cv.connectedComponents(regions)
    inside = cv.erode(regions, disk(3))
    areas = np.bincount(labels[inside > 0], minlength=n)
    areas[0] = 0
    j = areas.argmax()
    return int(areas[j]), (labels == j) & (labels > 0)


def grow(material, count, field, cut, candidate):
    # Revisit weaker boundary pixels without joining the foreign object to a neighbor.
    covered = cv.dilate(strongest(material, count), disk(4))
    possible = ((field > 0.75 * cut) & (covered == 0)).astype("B")
    possible = cv.morphologyEx(possible, cv.MORPH_CLOSE, np.ones((5, 5), "B"))
    n, groups = cv.connectedComponents(possible)
    overlap = np.bincount(groups[candidate], minlength=n)
    overlap[0] = 0
    return overlap[groups] > 0


@dataclass
class Unassigned:
    high: int
    low: int
    cut: float
    area: float
    limit: int

    @classmethod
    def learn(cls, mass, fragment, train, validation):
        color = fit_color(mass, train)
        if color is None or not len(mass.typical):
            return None
        area = fragment.template.sum() * fragment.scale**2
        model = cls(*color, area, 0)
        model.limit = max(model.inspect(mass, im)[0] for im in chain(train, validation))
        return model

    def inspect(self, mass, image):
        material = (mass.weights[bins(image)] >= mass.threshold).astype("B")
        field = color_measure(image, self.high, self.low)
        score, mask = core(material, len(mass.typical), field, self.cut)
        return score, mask, material, field

    def predict(self, mass, image, prior):
        size = prior.sum()
        if size > 2 * self.area:
            return prior
        score, mask, material, field = self.inspect(mass, image)
        if score <= self.limit:
            return prior
        proposal = grow(material, len(mass.typical), field, self.cut, mask)
        area = proposal.sum()
        if area < max(size, self.area / 2) or (proposal & prior).sum() < size / 2:
            return prior
        if material[proposal].sum() > area / 2:
            return prior
        return cv.dilate(proposal.astype("B"), disk(1)).astype(bool)
