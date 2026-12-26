"""Find changes of orientation by rotating expected detail before matching."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .atlas import detail
from .discovery import histogram


def rotated(kernel, angle):
    h, w = kernel.shape
    center = np.array([(w - 1) / 2, (h - 1) / 2])
    matrix = cv.getRotationMatrix2D(tuple(center), angle, 1)
    size = np.ceil(np.abs(matrix[:, :2]) @ [w, h] - 1e-6).astype(int)
    matrix[:, 2] += (size - 1) / 2 - center
    return cv.warpAffine(kernel, matrix, tuple(size)), matrix


def match(feature, part, angle):
    kernel, matrix = rotated(part.kernel, angle)
    h, w = kernel.shape
    size = np.array([w, h])
    center = part.origin + np.array(part.kernel.shape[::-1]) / 2
    x, y = np.maximum(0, np.rint(center - size / 2 - part.motion).astype(int))
    u, v = np.rint(center + size / 2 + part.motion).astype(int)
    roi = feature[y:v, x:u]
    if min(np.array(roi.shape) - kernel.shape) < 0:
        return -1, matrix
    _, score, _, (a, b) = cv.minMaxLoc(
        cv.matchTemplate(roi, kernel, cv.TM_CCOEFF_NORMED)
    )
    matrix[:, 2] += [a + x, b + y]
    return score, matrix


@dataclass
class Spin:
    recheck: object
    limits: dict
    alternatives: bool = False
    refine: bool = False

    @classmethod
    def learn(cls, recheck, val, *, alternatives=False, refine=False):
        if recheck is None:
            return None
        model = cls(recheck, {}, alternatives, refine)
        rows = np.array([[scores for _, scores, _ in model.measure(im)] for im in val])
        model.limits = {
            "minimum": rows[:, :, 0].min(0).tolist(),
            "gain": np.maximum(0, (rows[:, :, 1] - rows[:, :, 0]).max(0)).tolist(),
        }
        return model

    def measure(self, image):
        group = np.linalg.norm(
            self.recheck.prototypes - histogram(image), axis=1
        ).argmin()
        feature = detail(image)
        for index, part in enumerate(self.recheck.groups[group]):
            scores = [
                max(
                    (
                        match(feature, part, angle + delta)
                        for delta in ((-5, 0, 5) if self.refine else (0,))
                    ),
                    key=lambda pair: pair[0],
                )
                for angle in range(0, 360, 45)
            ]
            j = 1 + int(np.argmax([score for score, _ in scores[1:]]))
            upright = scores[0][0]
            if self.alternatives:
                upright = max(
                    [upright]
                    + [
                        match(feature, others[index], 0)[0]
                        for k, others in enumerate(self.recheck.groups)
                        if k != group
                    ]
                )
            yield part, (upright, scores[j][0], j), scores[j][1]

    def masks(self, image):
        result = {}
        for i, (part, (base, score, j), matrix) in enumerate(self.measure(image)):
            if score - base <= self.limits["gain"][i]:
                continue
            normal = self.limits["minimum"][i]
            h, w = part.kernel.shape
            actual = (
                cv.warpAffine(
                    np.ones((h, w), np.uint8),
                    matrix,
                    image.shape[1::-1],
                    flags=cv.INTER_NEAREST,
                )
                > 0
            )
            center = matrix @ [(w - 1) / 2, (h - 1) / 2, 1]
            x, y = np.rint(center - [(w - 1) / 2, (h - 1) / 2]).astype(int)
            union = actual.copy()
            union[max(y, 0) : y + h, max(x, 0) : x + w] = True
            for name, threshold in (("normal", normal), ("relative", 0.75 * normal)):
                if score >= threshold:
                    key = name + ("_reverse" if j == 4 else "_turn")
                    result[key] = result.get(key, False) | union
        return result


def prefer_turn(previous, area):
    return 2 * area > previous


@dataclass
class SpinInspector:
    prior: object
    spin: Spin | None

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed):
        from .tint import TintInspector

        prior = TintInspector.learn(train, val, seed)
        return cls(prior, Spin.learn(prior.prior.recheck, val, alternatives=True))

    def predict(self, image):
        previous = self.prior.predict(image)
        if self.spin is None:
            return previous
        rotated = self.spin.masks(image).get("normal_turn")
        if rotated is not None and prefer_turn(previous.sum(), rotated.sum()):
            return rotated
        if not previous.any():
            return previous
        detector = self.prior.prior.detector
        if detector.composition.predict(image).any():
            return previous
        surface = detector.prior.prior.residual.masks(image)
        if (
            np.array_equal(previous, surface["wide"])
            and surface["tight"].any()
            and surface["tight"].sum() < previous.sum()
        ):
            return surface["tight"]
        return previous
