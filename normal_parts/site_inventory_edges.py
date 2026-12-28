"""Find texture left after accounting for the visible inventory."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from . import extent_dense, mobile_texture, site_enclosure
from .mobile_residue import grow
from .site_arc_search import peak
from .site_partial_component import candidates
from .texture_residual import hull


def span_mask(image, model):
    record = extent_dense.observe(image, model.span.dense)
    return site_enclosure.occupied(
        image.shape[:2], model.compact.population, [], record, model.span
    )


def fit_texture(train, model, seed):
    data = np.empty((*train.shape[:3], 3), "uint8")
    for i, image in enumerate(train):
        data[i, :, :, :2] = mobile_texture.features(image)[0]
        data[i, :, :, 2] = span_mask(image, model)
    with torch.random.fork_rng(devices=[]):
        return mobile_texture.train_texture(data, seed)


def interior(compact, margin):
    width = 2 * margin * compact.population.radius + 1
    kernel = np.ones((width, width), "uint8")
    return cv.erode(compact.boundary.astype("uint8"), kernel) > 0


def explained(image, compact, radii, vote_limit):
    rows = candidates(compact, [image])[0][0, : compact.population.count]
    centers = rows[rows[:, 0] > compact.population.cutoff, 1:]
    known = np.zeros(image.shape[:2], "uint8")
    radius = len(compact.pattern) // 2
    for x, y in centers:
        cv.circle(known, (round(x), round(y)), radius, 1, -1)
    if len(centers) < compact.population.count and radii is not None:
        strength, point = peak(image, radii, centers, compact.boundary)
        if strength > vote_limit:
            cv.circle(known, tuple(point), radius, 1, -1)
    return known > 0


@dataclass
class InventoryEdges:
    net: torch.nn.Module
    region: np.ndarray
    radii: tuple | None
    vote_limit: float
    limit: int = 0

    @classmethod
    def learn(cls, model, train, validation, seed, arc, search):
        if model.span is None or min(train.shape[1:3]) <= 64:
            return None
        region = interior(model.compact, 4)
        if not region.any():
            return None
        net = fit_texture(train, model, seed)
        detector = cls(
            net,
            region,
            arc.radii if arc and search else None,
            search.limit if search else 0.0,
        )
        detector.limit = max(detector.measure(model, image)[0] for image in validation)
        return detector

    @torch.no_grad()
    def measure(self, model, image):
        inputs, grad = mobile_texture.features(image)
        neural = cv.resize(self.net.raw(inputs), image.shape[1::-1]) > 0
        known = explained(image, model.compact, self.radii, self.vote_limit)
        valid = self.region & ~grow(neural | known, 7)
        return mobile_texture.strongest(valid & (grad > 12))

    def predict(self, model, image, prior):
        if prior.any():
            return prior
        score, remaining = self.measure(model, image)
        return hull(remaining) if score > self.limit else prior
