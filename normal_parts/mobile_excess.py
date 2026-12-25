"""Localize interchangeable surplus parts and distinguish unfamiliar insertions."""

import numpy as np
import torch
from scipy.spatial import cKDTree

from .mobile_parts import radial


def bounds(profile, radius):
    """Estimate both sides of the dominant brightness peak, including soft edges."""
    peak = int(profile.argmax())
    if not 0 < peak < len(profile) - 1 or profile[peak] <= max(profile[0], profile[-1]):
        return None

    # Trace the peak outward until the contrast falls to one third on each side.
    def crossing(values):
        level = (values[0] + 2 * values[-1]) / 3
        i = int(np.flatnonzero(values <= level)[0])
        return i - 1 + (values[i - 1] - level) / (values[i - 1] - values[i])

    scale = 1.8 * radius / (len(profile) - 1)
    return (peak - crossing(profile[peak::-1])) * scale, (
        peak + crossing(profile[peak:])
    ) * scale


def refine(image, point, radius):
    """Choose the nearby center with the sharpest radial transitions."""
    step = max(1, round(radius / 5))
    y, x = np.mgrid[-step : step + 1, -step : step + 1]
    points = point + np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    codes = radial(image, points, radius)
    mean = codes[:, : codes.shape[1] // 2]
    score = np.linalg.norm(np.diff(mean, axis=1), axis=1)
    idx = score.argmax()
    return points[idx, :2], mean[idx]


class MobileExcess:
    @torch.no_grad()
    def encode(self, codes):
        t = torch.tensor(
            (codes - self.types.mean) / self.types.scale, dtype=torch.float32
        )
        return self.types.net[:2](t).numpy()

    def distance(self, codes):
        return self.tree.query(self.encode(codes), k=3)[0][..., -1]

    @classmethod
    def learn(cls, mobile, train, validation):
        self = cls()
        self.types = mobile.types
        self.radius = mobile.radius

        def codes(images):
            return np.stack(
                [radial(im, mobile.locate(im)[:-1], self.radius) for im in images]
            )

        data = codes(train)
        labels = self.types.identify(data)[0]
        self.extents = []
        for k in range(len(self.types.expected)):
            group = data[labels == k]
            if len(group) < 3:
                return None
            extent = bounds(group[:, : data.shape[-1] // 2].mean(0), self.radius)
            if extent is None:
                return None
            self.extents.append(extent)
        encoded = self.encode(data)
        self.tree = cKDTree(encoded.reshape(-1, encoded.shape[-1]))
        self.limit = float(self.distance(codes(validation)).max())
        return self

    def select(self, codes):
        kinds = self.types.identify(codes)[0]
        expected = self.types.expected
        counts = np.bincount(kinds, minlength=len(expected))
        excess = (counts > expected)[kinds]
        unknown = self.distance(codes) > self.limit
        # A single unfamiliar part must account for the whole surplus.
        if unknown.sum() == 1 and np.array_equal(
            np.bincount(kinds[~unknown], minlength=len(expected)), expected
        ):
            return kinds, unknown, True
        return kinds, excess, False

    def predict(self, image, points):
        kinds, active, novel = self.select(radial(image, points, self.radius))
        mask = np.zeros(image.shape[:2], bool)
        y, x = np.ogrid[: mask.shape[0], : mask.shape[1]]
        for j in np.flatnonzero(active):
            center, profile = refine(image, points[j], self.radius)
            extent = bounds(profile, self.radius) if novel else self.extents[kinds[j]]
            if extent is None:
                return None
            lo, hi = extent
            distance = np.hypot(x - center[0], y - center[1])
            mask |= (distance >= lo) & (distance <= hi)
        if not mask.any():
            return None
        return mask, "unfamiliar_part" if novel else "extra"
