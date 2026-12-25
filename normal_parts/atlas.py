"""Estimate local coordinate systems by aligning the learned motion regions."""

import cv2 as cv
import numpy as np


def detail(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")
    return np.maximum(cv.GaussianBlur(gray, (0, 0), 3) - gray, 0)


def patch(image, center, half):
    x, y = center
    w, h = half
    return image[y - h : y + h, x - w : x + w]


def locate(feature, kernel, anchor=None, radius=None):
    h, w = kernel.shape
    x0 = y0 = 0
    if anchor is not None:
        x, y = anchor
        x0 = max(0, x - radius - w // 2)
        y0 = max(0, y - radius - h // 2)
        feature = feature[y0 : y + radius + h // 2, x0 : x + radius + w // 2]
    response = cv.matchTemplate(feature, kernel, cv.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv.minMaxLoc(response)
    return score, (x + x0 + w // 2, y + y0 + h // 2)


class Atlas:
    def __init__(self, features, labels, box):
        x, y, w, h = box
        self.center = (x + w // 2, y + h // 2)
        self.half = (max(4, round(w * 0.32)), max(4, round(h * 0.29)))
        radius = round(max(w, h) * 0.3)
        self.kernels = []
        for k in np.unique(labels):
            subset = features[labels == k]
            # Start from a high-contrast normal view near the median pose.
            samples = np.array([patch(f, self.center, self.half) for f in subset])
            similarity = np.mean(samples * samples.mean(axis=0), axis=(1, 2))
            kernel = samples[similarity.argmax()].copy()
            for _ in range(3):
                aligned = [
                    patch(f, locate(f, kernel, self.center, radius)[1], self.half)
                    for f in subset
                ]
                kernel = np.median(aligned, axis=0)
            self.kernels.append(kernel)
        matches = [self.match(f) for f in features]
        self.conf = np.array([s for s, p in matches])
        self.poses = np.array([p for s, p in matches])
        self.anchor = np.median(self.poses, axis=0).round().astype(int)
        self.displacement = np.percentile(abs(self.poses - self.anchor), 99, axis=0)
        self.floor = np.percentile(self.conf.max(1), 1)
        self.box = box

    def match(self, feature):
        matches = [locate(feature, k) for k in self.kernels]
        scores = np.array([s for s, p in matches])
        return scores, matches[scores.argmax()][1]

    def fit_range(self, samples, labels):
        """Estimate a normal intensity envelope in the local coordinate system."""
        self.limits = []
        for k in range(len(self.avg)):
            subset = samples[labels == k]
            lo, hi = np.percentile(subset, [5, 95], axis=0).astype("f")
            kernel = np.ones((5, 5), "uint8")
            self.limits.append((cv.erode(lo, kernel), cv.dilate(hi, kernel)))
        peaks = []
        for sample, k in zip(samples, labels):
            lo, hi = self.limits[k]
            gap = cv.blur(
                np.maximum(np.maximum(lo - sample, sample - hi), 0).mean(2), (5, 5)
            )
            peaks.append(np.max(gap))
        self.limit = max(1.0, np.percentile(peaks, 99))


def pad_mask(mask, width):
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * width + 1, 2 * width + 1))
    return cv.dilate(mask.astype("uint8"), kernel).astype(bool)


def salient(values):
    scale = np.percentile(values, 99.9)
    normalized = np.uint8(np.clip(values * (255 / max(scale, 1e-4)), 0, 255))
    threshold, _ = cv.threshold(normalized, 0, 255, cv.THRESH_OTSU)
    return normalized > threshold
