"""Measure sustained evidence within connected regions of unlikely patches."""

import cv2 as cv
import numpy as np


def regions(detector, image):
    field = detector.fields(image)["both"]
    base = detector.patches.baseline
    score = field - base
    count, labels = cv.connectedComponents(np.uint8(field > 0.5 * base))
    positive = score.clip(0)
    mass = np.bincount(labels.ravel(), weights=positive.ravel(), minlength=count)
    peak = np.zeros(count)
    np.maximum.at(peak, labels, positive)
    mass[0] = peak[0] = 0
    return labels, {"peak": peak, "mass": mass, "joint": np.sqrt(peak * mass)}


def project(labels, values, limit, shape):
    selected = np.uint8(values[labels] > limit)
    return cv.resize(selected, shape[::-1], interpolation=cv.INTER_NEAREST) > 0


class SupportedPatches:
    """Let later component checks refine a region that lacks an isolated peak."""

    def __init__(self, detector, validation):
        self.detector = detector
        self.limit = max(regions(detector, im)[1]["mass"].max() for im in validation)

    def masks(self, image):
        masks = self.detector.masks(image)
        if not masks["stable"].any():
            labels, values = regions(self.detector, image)
            masks["stable"] = project(
                labels, values["mass"], self.limit, image.shape[:2]
            )
        return masks


class RegionalInspector:
    @classmethod
    def learn(cls, train, val, seed):
        from .anchor_review import AnchorReview
        from .color_distance import SharedInspector
        from .spatial_tip import find_stage
        from .variant_residual import RegisteredFallback

        inspector = AnchorReview.learn(train, val, seed)
        if inspector.route == "mobile":
            shared = find_stage(inspector, SharedInspector)
            stage = find_stage(shared.detector, RegisteredFallback)
            stage.patches = SupportedPatches(stage.patches, val)
        return inspector


def fill_empty(prior, detector, limit, image):
    if prior.any() or detector is None:
        return prior
    labels, values = regions(detector, image)
    return project(labels, values["mass"], limit, prior.shape)


def regional_limit(detector, validation):
    return max(regions(detector, im)[1]["mass"].max() for im in validation)


class RegionalRescue:
    """Apply regional evidence only after every earlier check has run."""

    def __init__(self, prior, detector, validation):
        self.prior = prior
        self.route = prior.route
        self.detector = detector
        self.limit = (
            regional_limit(detector, validation) if detector is not None else None
        )

    @classmethod
    def learn(cls, train, val, seed):
        from .anchor_review import AnchorReview
        from .color_distance import SharedInspector
        from .spatial_tip import find_stage
        from .variant_residual import RegisteredFallback

        prior = AnchorReview.learn(train, val, seed)
        detector = None
        if prior.route == "mobile":
            shared = find_stage(prior, SharedInspector)
            detector = find_stage(shared.detector, RegisteredFallback).patches
        return cls(prior, detector, val)

    def predict(self, image):
        return fill_empty(self.prior.predict(image), self.detector, self.limit, image)
