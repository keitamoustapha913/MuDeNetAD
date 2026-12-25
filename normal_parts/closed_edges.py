"""Look for unusual closed regions anywhere on a normal product."""

import cv2 as cv
import numpy as np


def contours(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    for sigma, level in ((1, 15), (2, 35)):
        blur = cv.GaussianBlur(gray, (0, 0), sigma)
        edge = cv.Canny(blur, level, 2 * level, L2gradient=True)
        joined = cv.morphologyEx(edge, cv.MORPH_CLOSE, np.ones((3, 3), "uint8"))
        for c in cv.findContours(joined, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]:
            area = cv.contourArea(c)
            if 120 < area < 10000 and area / cv.contourArea(cv.convexHull(c)) > 0.7:
                yield c


def observe(image):
    regions = list(contours(image))
    if not regions:
        return regions, np.empty((0, 24), dtype="f")
    boxes = np.float32([cv.boundingRect(c) for c in regions])
    center = boxes[:, :2] + (boxes[:, 2:] - 1) * 0.5
    axis = (np.arange(24, dtype="f") - 11.5) / 12
    grid = np.stack(np.meshgrid(axis, axis), -1)
    coords = grid[None] * boxes[:, None, None, 2:] + center[:, None, None, :]
    pixels = (
        cv.remap(
            image,
            coords.reshape(-1, 24, 2),
            None,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REFLECT,
        )
        .reshape(-1, 24, 24, 3)
        .astype("f")
    )
    radius = np.linalg.norm(grid, axis=-1)
    features = []
    for a, b in [(0, 0.32), (0.32, 0.5), (0.5, 0.7), (0.7, 1)]:
        x = pixels[:, (radius >= a) & (radius < b)]
        features.extend((x.mean(1), x.std(1)))
    return regions, np.column_stack(features)


class EdgeMemory:
    """Compare the same proposed region in raw and standardized color space."""

    def __init__(self, train, val):
        from scipy.spatial import cKDTree

        self.scale = train.std(0).clip(1)
        self.raw = cKDTree(train)
        self.standard = cKDTree(train / self.scale)
        self.limits = self.distances(val).max(0).clip(1e-6)

    def distances(self, features):
        return np.column_stack(
            (self.raw.query(features)[0], self.standard.query(features / self.scale)[0])
        )

    @classmethod
    def learn(cls, train, val):
        def collect(images):
            return np.vstack([observe(im)[1] for im in images])

        x, y = collect(train), collect(val)
        return cls(x, y) if len(x) and len(y) else None

    def proposals(self, image):
        regions, features = observe(image)
        if not regions:
            return {}
        raw, standard = (self.distances(features) / self.limits).T
        result = {}
        for key, z in (
            ("raw", raw),
            ("standard", standard),
            ("both", np.minimum(raw, standard)),
        ):
            i = z.argmax()
            if z[i] > 1:
                mask = np.zeros(image.shape[:2], dtype="uint8")
                cv.drawContours(mask, regions, int(i), 1, -1)
                result[key] = mask.astype(bool)
        if "both" in result:
            z = np.minimum(raw, standard)
            best = z.argmax()
            other = []
            for j in np.flatnonzero(z > 1):
                if j == best:
                    continue
                mask = np.zeros(image.shape[:2], dtype="uint8")
                cv.drawContours(mask, regions, int(j), 1, -1)
                other.append(mask.astype(bool))
            supported = enclosing(result["both"], other)
            if supported is not None:
                result["enclosing"] = supported
        return result

    def predict(self, image):
        return self.proposals(image).get("enclosing")


def enclosing(best, others):
    """Require a distinct outline covering most of the smaller region."""
    selected = None
    area = best.sum()
    for candidate in others:
        size = candidate.sum()
        if size == area or 2 * (best & candidate).sum() <= min(area, size):
            continue
        larger = candidate if size > area else best
        if selected is None or larger.sum() > selected.sum():
            selected = larger
    return selected


class ClosedEdgeDetector:
    def __init__(self, prior, memory):
        self.prior = prior
        self.memory = memory

    @classmethod
    def learn(cls, train, val, seed=42):
        from .landmark_band import BandDetector

        return cls(BandDetector.learn(train, val, seed), EdgeMemory.learn(train, val))

    def predict(self, image):
        before = self.prior.predict(image)
        if self.memory is None or before.any():
            return before
        detected = self.memory.predict(image)
        return before if detected is None else detected
