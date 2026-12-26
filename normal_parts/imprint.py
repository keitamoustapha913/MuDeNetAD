"""Recheck a component by finding the expected fine detail in its neighborhood."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .atlas import detail
from .discovery import appearance_modes, histogram
from .role_exchange import extent
from .role_rotation import crop


@dataclass
class Imprint:
    origin: np.ndarray
    kernel: np.ndarray
    radius: int
    low: np.ndarray | None = None
    high: np.ndarray | None = None
    motion: np.ndarray | None = None
    rotate: bool = False

    def locate(self, feature):
        h, w = self.kernel.shape
        x, y = self.origin
        l, t = max(0, x - self.radius), max(0, y - self.radius)
        roi = feature[t : y + h + self.radius, l : x + w + self.radius]
        scores = cv.matchTemplate(roi, self.kernel, cv.TM_CCOEFF_NORMED)
        _, score, _, (u, v) = cv.minMaxLoc(scores)
        return score, (l + u, t + v)

    def transform(self, feature, position):
        h, w = self.kernel.shape
        x, y = position
        matrix = np.eye(2, 3, dtype="f")
        if self.rotate:
            try:
                _, candidate = cv.findTransformECC(
                    self.kernel,
                    feature[y : y + h, x : x + w],
                    matrix.copy(),
                    cv.MOTION_EUCLIDEAN,
                    (cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 15, 1e-4),
                )
                corners = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
                shift = corners @ candidate[:, :2].T + candidate[:, 2] - corners
                if np.abs(shift).max() < min(w, h) * 0.2:
                    matrix = candidate
            except cv.error:
                pass
        matrix[:, 2] += position
        return matrix

    def sample(self, image, matrix):
        return cv.warpAffine(
            image,
            matrix,
            self.kernel.shape[::-1],
            flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
        )

    @classmethod
    def learn(cls, images, features, center, bounds, radius, rotate=False):
        lo, hi = bounds
        x, y = np.rint(center + lo).astype(int)
        w, h = hi - lo
        samples = np.stack([f[y : y + h, x : x + w] for f in features])
        reference = samples.mean(0)
        idx = (samples * reference).mean((1, 2)).argmax()
        model = cls(np.array([x, y]), samples[idx], radius, rotate=rotate)
        for _ in range(3):
            origins = [model.locate(f)[1] for f in features]
            model.kernel = np.median(
                np.stack(
                    [
                        model.sample(f, model.transform(f, (a, b)))
                        for f, (a, b) in zip(features, origins, strict=True)
                    ]
                ),
                0,
            )
        model.origin = np.rint(np.median(origins, 0)).astype(int)
        model.motion = np.maximum(1, np.abs(np.array(origins) - model.origin).max(0))
        aligned = np.stack(
            [
                model.sample(im, model.transform(f, xy))
                for im, f, xy in zip(images, features, origins, strict=True)
            ]
        )
        low, high = np.percentile(aligned, [5, 95], axis=0).astype("f")
        element = np.ones((5, 5), np.uint8)
        model.low = cv.erode(low, element)
        model.high = cv.dilate(high, element)
        return model

    def measure(self, image, feature):
        score, (x, y) = self.locate(feature)
        matrix = self.transform(feature, (x, y))
        patch = self.sample(image, matrix)
        deviation = np.maximum(np.maximum(self.low - patch, patch - self.high), 0)
        field = cv.blur(deviation.mean(2), (5, 5))
        return (
            score,
            matrix,
            field,
            float(np.max(abs(np.array([x, y]) - self.origin) / self.motion)),
        )


@dataclass
class Recheck:
    prototypes: np.ndarray
    groups: list
    limits: dict

    @classmethod
    def learn(cls, train, val, points, side, seed, *, rotate=False):
        labels = appearance_modes(train, seed)
        if len(np.unique(labels)) < 2:
            return None
        bounds = [
            extent(
                np.stack(
                    [crop(im, pt, side) for im, pt in zip(train, ps, strict=True)]
                ),
                labels,
            )
            for ps in points.transpose(1, 0, 2)
        ]
        if any(b is None for b in bounds):
            return None
        centers = points.mean(0)
        hist = np.stack([histogram(im) for im in train])
        prototypes = []
        groups = []
        for k in np.unique(labels):
            images = train[labels == k]
            features = [detail(im) for im in images]
            prototypes.append(hist[labels == k].mean(0))
            groups.append(
                [
                    Imprint.learn(images, features, c, b, side // 3, rotate)
                    for c, b in zip(centers, bounds, strict=True)
                ]
            )
        model = cls(np.stack(prototypes), groups, {})
        measurements = [model.measure(im) for im in val]
        for j in range(len(centers)):
            scores, _, fields, shifts = zip(*(r[j] for r in measurements), strict=True)
            model.limits[str(j)] = [
                float(min(scores)),
                float(np.max(fields)),
                max(1.0, max(shifts)),
            ]
        return model

    def measure(self, image):
        group = np.linalg.norm(self.prototypes - histogram(image), axis=1).argmin()
        feature = detail(image)
        return [model.measure(image, feature) for model in self.groups[group]]

    def predict(self, image):
        local = np.zeros(image.shape[:2], bool)
        ratios = []
        for j, (score, matrix, field, shift) in enumerate(self.measure(image)):
            floor, limit, movement = self.limits[str(j)]
            ratios.append(
                [
                    score / max(floor, 1e-6),
                    float(field.max()) / max(limit, 1e-6),
                    shift / movement,
                ]
            )
            if field.max() > limit:
                _, labels = cv.connectedComponents(np.uint8(field > limit * 0.35))
                mask = np.isin(labels, np.unique(labels[field > limit]))
                local |= (
                    cv.warpAffine(
                        mask.astype("uint8"),
                        matrix,
                        image.shape[1::-1],
                        flags=cv.INTER_NEAREST,
                    )
                    > 0
                )
        return ratios, local


def decision(ratios, previous, local, component, protected, threshold=2.0):
    """Keep relationship alarms and displacements distinct from local damage."""
    similarity = min(row[0] for row in ratios)
    peak = max(row[1] for row in ratios)
    movement = max(row[2] for row in ratios)
    if not previous:
        return "local" if peak > threshold and local else "previous"
    if component != previous or protected or movement > 1:
        return "previous"
    if similarity >= 1 and not local:
        return "surface"
    if similarity > 0.5 and local:
        return "local"
    return "previous"


@dataclass
class ImprintInspector:
    prior: object
    recheck: Recheck | None
    detector: object

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed):
        from .color_distance import SharedInspector
        from .junction import JunctionInspector
        from .landmark_targets import correspondence

        prior = JunctionInspector.learn(train, val, seed)
        if prior.route != "context":
            return cls(prior, None, None)
        shared = prior
        while not isinstance(shared, SharedInspector):
            shared = shared.prior
        detector = shared.detector
        composition = detector.composition
        if composition.model.partial is None or detector.prior.prior.residual is None:
            return cls(prior, None, None)
        locator = composition.detector
        points = correspondence(np.stack([locator.locate(im)[0][:-1] for im in train]))
        side = 3 * round(locator.radius * max(train.shape[1:3]) / 96)
        return cls(
            prior, Recheck.learn(train, val, points, side, seed, rotate=True), detector
        )

    def predict(self, image):
        previous = self.prior.predict(image)
        if self.recheck is None:
            return previous
        ratios, local = self.recheck.predict(image)
        component = 0
        protected = False
        if previous.any():
            composition = self.detector.composition
            row = np.column_stack(composition.detector.locate(image))
            options = composition.model.partial.proposals(image, row)
            protected = bool(options.keys() & {"paired", "visible", "band"})
            component = composition.model.predict(image, row).sum()
        action = decision(ratios, previous.sum(), local.sum(), component, protected)
        if action == "surface":
            return self.detector.prior.prior.residual.masks(image)["wide"]
        return local if action == "local" else previous
