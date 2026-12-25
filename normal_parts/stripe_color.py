"""Predict a thin strip of surface color from two parallel flanks."""

import cv2 as cv
import numpy as np
import torch

from .ring_color import RADIUS, RingPredictor, RingSurface

# Normalized 128-pixel crops, sampled at every second pixel. Leave enough
# margin for the filter, its offset, and the 3x3 neighborhood check.
INTERIOR = RADIUS < 24


def filters():
    y, x = np.mgrid[-8:9, -8:9]
    for angle in np.arange(8) * np.pi / 8:
        u, v = np.cos(angle), -np.sin(angle)
        kernel = np.float32((abs(y * u + x * v) < 1.5) & (x * x + y * y <= 64))
        yield kernel / kernel.sum(), (round(4 * u), round(4 * v))


FILTERS = tuple(filters())


def observations(crop):
    """Use only parallel, disjoint supports. Ignore the padded border."""
    image = crop[:, :, :3].astype("f")
    if image.shape != (128, 128, 3):
        raise ValueError("Expected a 128 by 128 component crop")
    result = []
    for kernel, (dy, dx) in FILTERS:
        band = cv.filter2D(image, -1, kernel)
        left = np.roll(band, (dy, dx), (0, 1))[::2, ::2]
        right = np.roll(band, (-dy, -dx), (0, 1))[::2, ::2]
        residual = band[::2, ::2] - (left + right) * 0.5
        result.append(np.concatenate([left, right, residual], -1))
    return np.stack(result)


@torch.no_grad()
def fields(model, crop):
    values = torch.from_numpy(observations(crop))
    score = model.score((values - model.mean) @ model.transform).numpy().max(0)
    return np.stack([score, cv.blur(score, (3, 3))])


def limits(values):
    alarm = np.full(values.shape[1:], np.inf, "f")
    floor = np.full(RADIUS.shape, np.inf, "f")
    for start in range(0, 24, 4):
        band = (RADIUS >= start) & (RADIUS < start + 4)
        alarm[:, band] = values[:, :, band].max((0, 2))[:, None]
        floor[band] = np.quantile(values[:, 1, band], 0.999)
    return alarm, floor


class StripeModel:
    def __init__(self, model, values):
        self.model = model
        self.alarm, self.floor = limits(values)
        self.samples = len(values)

    def detect(self, crop):
        raw = fields(self.model, crop)
        if not (raw > self.alarm).all(0).any():
            return None
        return raw[1] > self.floor


class StripeSurface(RingSurface):
    expand = False

    @classmethod
    def learn(cls, inventory, train, validation, seed):
        def collect(images):
            for image in images:
                found = inventory.components(image)
                if found is not None:
                    for row, kind in zip(*found, strict=True):
                        yield int(kind), inventory.surface.crop(image, row, kind)

        examples = list(collect(train))
        held = list(collect(validation))
        if not examples or not held:
            return cls(inventory, {})
        rng = np.random.default_rng(seed)
        sampled = []
        for _, crop in examples:
            values = observations(crop)[:, RADIUS < 24.5].reshape(-1, 9)
            sampled.append(values[rng.integers(len(values), size=384)])
        model = RingPredictor.fit(np.vstack(sampled), seed, steps=1100)
        kinds = {k for k, _ in examples} & {k for k, _ in held}
        groups = {k: [] for k in kinds}
        for k, crop in examples + held:
            if k in groups:
                groups[k].append(fields(model, crop))
        return cls(
            inventory,
            {k: StripeModel(model, np.stack(group)) for k, group in groups.items()},
        )

    def report(self):
        return {str(k): model.samples for k, model in self.models.items()}
