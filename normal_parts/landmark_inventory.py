"""Test whether learned image landmarks support missing and extra part alarms."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist, pdist

from .landmark_targets import correspondence, spread


@dataclass
class LandmarkInventory:
    model: object
    threshold: float
    centers: np.ndarray
    limits: np.ndarray
    radius: float
    fixed: bool
    agreement: float = 0.0
    separated: bool = False

    @classmethod
    def learn(cls, model, normal, *, fixed=None):
        """Estimate how weak a true response can be and where it can occur."""
        k = model.count
        observations = [model.locate(im) for im in normal]
        scores = np.stack([s for p, s in observations])
        last = np.quantile(scores[:, k - 1], 0.1)
        extra = scores[:, k]
        extra = extra[np.isfinite(extra)]
        if not len(extra) or not np.isfinite(last):
            return None
        high = np.quantile(extra, 0.9)
        if high >= last:
            return None
        threshold = (high + last) / 2
        complete = [p[:k] for p, s in observations if s[k - 1] >= threshold > s[k]]
        if len(complete) < 8:
            return None
        points = correspondence(np.stack(complete))
        centers = np.median(points, axis=0)
        separation = pdist(centers).min()
        separated = bool(2 * spread(points).max() < separation)
        # Circular envelopes can touch even when observations are consistently
        # closest to their own slot. Remove the query from the reference centers.
        correct = []
        for i, pose in enumerate(points):
            other = np.median(np.delete(points, i, axis=0), axis=0)
            nearest = cdist(pose, other).argmin(1)
            correct.append(nearest == np.arange(k))
        agreement = float(np.mean(correct))
        if fixed is None:
            fixed = agreement >= 0.95
        cell = max(normal[0].shape[:2]) / 96
        limits = np.linalg.norm(points - centers, axis=-1).max(0) + cell
        radius = getattr(model, "radius", 3) * cell
        return cls(
            model, threshold, centers, limits, radius, fixed, agreement, separated
        )

    def violations(self, points, scores):
        """Match confident peaks one to one, allowing unseen and unfilled slots."""
        strong = points[scores >= self.threshold]
        if not self.fixed:
            # Missing free-moving parts have no identifiable location.
            return [], []
        distances = cdist(self.centers, strong)
        allowed = distances <= self.limits[:, None]
        # Maximize the number of valid assignments before minimizing distance.
        cost = distances / self.limits[:, None]
        i, j = linear_sum_assignment(np.where(allowed, cost, len(self.centers) + 1))
        ok = allowed[i, j]
        missing = np.delete(self.centers, i[ok], axis=0)
        extra = np.delete(strong, j[ok], axis=0)
        return list(missing), list(extra)

    def predict(self, image):
        points, scores = self.model.locate(image)
        missing, extra = self.violations(points, scores)
        mask = np.zeros(image.shape[:2], np.uint8)
        for p in missing + extra:
            cv.circle(mask, tuple(np.rint(p).astype(int)), round(self.radius), 1, -1)
        return mask.astype(bool), int((scores >= self.threshold).sum())
