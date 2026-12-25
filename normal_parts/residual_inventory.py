"""Look for missing mobile parts beyond the strongest observed component."""

from dataclasses import dataclass

import numpy as np
import torch

from .mobile_scan import batch, response


@torch.no_grad()
def profile(scan, image, point):
    """Count active and available cells in rings one feature cell wide."""
    x = batch(image[None], 2)
    inside = scan.region[::2, ::2][: x.shape[2], : x.shape[3]][7:-7, 7:-7]
    field = scan.texture(x)[0, 0].numpy()
    y, u = np.nonzero(inside)
    # Valid dilated convolutions remove seven cells at each edge.
    distance = np.hypot((u + 7) * 2 + 1 - point[0], (y + 7) * 2 + 1 - point[1])
    ring = np.floor(distance / 2).astype(int)
    width = int(np.ceil(np.hypot(*image.shape[:2]) / 2)) + 1
    active = field[inside] > (scan.index + 1) * 0.5
    return np.stack([np.bincount(r, minlength=width) for r in (ring, ring[active])])


def calibrate(profiles):
    """Use the first loss of majority support to estimate the visible core."""
    available, active = profiles.sum(0)
    below = np.flatnonzero((available > 0) & (active * 2 < available))
    if not len(below) or not below[0]:
        return None
    radius = int(below[0])
    residual = profiles[:, 1, radius:].sum(1)
    if residual.min() <= 0:
        return None
    return radius, int(residual.min())


@dataclass
class ResidualInventory:
    scan: object
    detector: object
    radius: int
    minimum: int

    @classmethod
    def learn(cls, scan, detector, val, rows):
        if scan.count < 2:
            return None
        fit = calibrate(
            np.stack(
                [profile(scan, im, row[0]) for im, row in zip(val, rows, strict=True)]
            )
        )
        if fit is None:
            return None
        return cls(scan, detector, *fit)

    def evaluate(self, image, row):
        scan = self.scan
        _, rotated = response(scan.center, image[None], scan.count)[0]
        if rotated >= scan.limits[2]:
            return None
        active = profile(scan, image, row[0])[1]
        return int(active.sum()), int(active[self.radius :].sum())

    def recover(self, image):
        row = np.column_stack(self.detector.locate(image))
        counts = self.evaluate(image, row)
        if counts is None:
            return None
        total, rest = counts
        if total >= self.scan.limits[3] and rest < self.minimum:
            return self.scan.space.predict(image)
        return None


@dataclass
class ResidualDetector:
    prior: object
    inventory: ResidualInventory | None

    @classmethod
    def learn(cls, train, val, seed=42):
        from .component_context import ComponentContext
        from .shared_coverage import CoverageDetector

        prior = CoverageDetector.learn(train, val, seed)
        stage = prior
        while not isinstance(stage, ComponentContext):
            stage = stage.prior
        logic = stage.logical
        if logic.route != "mobile":
            return cls(prior, None)
        rows = [np.column_stack(logic.detector.locate(im)) for im in val]
        return cls(
            prior, ResidualInventory.learn(logic.base, logic.detector, val, rows)
        )

    def predict(self, image):
        if self.inventory is not None:
            mask = self.inventory.recover(image)
            if mask is not None and mask.any():
                return mask
        return self.prior.predict(image)
