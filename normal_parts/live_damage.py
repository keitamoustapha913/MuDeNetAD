"""Refine warnings using angular defects, enlarged objects and enclosure tears."""

import cv2 as cv
import numpy as np

from . import angular_damage as angular
from . import enclosure_damage as enclosure
from . import enlarged_parts as enlarged
from .live_grid import restore
from .mobile_counts import discover, gray_image


def normalize(gray, spec):
    scale = 6 / spec[3]
    if scale != 1:
        gray = cv.resize(gray, None, fx=scale, fy=scale)
    return gray if spec[1] == 1 else 255 - gray


def angular_mask(image, spec, fitted):
    templates, radii, limit, model, threshold = fitted
    samples = angular.sample(image[None], templates, spec[4])
    scores, z = angular.response(model, samples, limit)
    k = scores[0].argmax()
    if scores[0, k] <= threshold:
        return None
    return angular.segment(image.shape, samples[0][0, k, :2], z[0, k], radii)


def enlarged_mask(image, fitted):
    templates, outer, model, thresholds = fitted
    batch = enlarged.measure(image[None], templates)
    proposal = batch[0][0]
    peak, r = proposal
    if peak[3] * r <= 9 or enlarged.scores(model, batch)[0, -1] <= thresholds[-1]:
        return None
    return enlarged.mask(image.shape, proposal, outer)


def fit_damage(train, valid, seed):
    sample = np.stack([gray_image(im) for im in train[:64]])
    spec = discover(sample)
    mobile = spec[0] >= 0.6
    frame = enclosure.eligible(sample[:32])
    if not mobile and not frame:
        return None
    x = np.stack([gray_image(im) for im in train])
    y = np.stack([gray_image(im) for im in valid])
    edges = enclosure.fit_normal(x, y, seed) if frame else None
    ring = size = None
    if mobile:
        a, b = (np.stack([normalize(im, spec) for im in seq]) for seq in (x, y))
        ring = angular.fit_normal(a, b, spec, seed)
        size = enlarged.fit_normal(a, b, spec, seed)
    if ring is None and size is None and edges is None:
        return None

    def predict(image, prior):
        gray = gray_image(image)
        if mobile:
            normalized = normalize(gray, spec)
            if ring is not None and (not prior.any() or prior.sum() > prior.size / 4):
                candidate = angular_mask(normalized, spec, ring)
                if candidate is not None:
                    prior = restore(candidate, prior.shape)
            if size is not None:
                candidate = enlarged_mask(normalized, size)
                if candidate is not None:
                    projected = restore(candidate, prior.shape)
                    if 4 * prior.sum() < projected.sum():
                        prior = projected
        if edges is not None:
            cut, *params = edges
            observation = enclosure.observe(gray, cut)
            if observation is not None:
                hit = enclosure.propose(observation, *params)
                if hit is not None:
                    projected = restore(hit[1][-1], prior.shape)
                    if 4 * prior.sum() < projected.sum():
                        prior = projected
        return prior

    return predict
