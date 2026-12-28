"""Localize unusually dark, dull or smooth patches inside learned material regions."""

from dataclasses import dataclass
from itertools import chain

import cv2 as cv
import numpy as np

from .site_material_codes import encode, patches

WINDOWS = (5, 11, 17)


def features(image):
    small = cv.resize(
        image,
        ((image.shape[1] + 3) // 4, (image.shape[0] + 3) // 4),
        interpolation=cv.INTER_AREA,
    )
    gray = cv.cvtColor(small, cv.COLOR_BGR2GRAY).astype("f")
    saturation = cv.cvtColor(small, cv.COLOR_BGR2HSV)[:, :, 1].astype("f")
    raw = np.dstack([gray, saturation, gray * gray])
    layers = []
    for width in WINDOWS:
        values = cv.blur(raw, (width, width))
        variation = np.sqrt((values[:, :, 2] - values[:, :, 0] ** 2).clip(0))
        layers.extend([values[:, :, 0], values[:, :, 1], variation])
    return np.stack(layers, -1)


def relative(values):
    return values.min(-2) / values.mean(-2).clip(1e-6)


def support(mask, shape):
    return cv.resize(mask.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST) > 0


@dataclass
class Contrast:
    index: int
    region: np.ndarray
    core: np.ndarray
    minimum: np.ndarray
    cut: np.ndarray

    def refine(self, field):
        values = field[self.core]
        ratios = relative(values) / self.minimum.clip(1e-6)
        ratios[self.minimum <= 0] = np.inf
        index = int(ratios.argmin())
        if ratios[index] >= 1:
            return self.region
        channel = field[:, :, index]
        roi = self.region[::4, ::4]
        active = (channel < self.cut[index]) & roi
        _, labels = cv.connectedComponents(active.astype("B"))
        peak = np.where(self.core, channel, np.inf).argmin()
        target = labels.flat[peak]
        if not target:
            return self.region
        mask = labels == target
        if mask.sum() > 0.5 * roi.sum():
            return self.region
        if index % 3 == 2:
            radius = round(WINDOWS[index // 3] / 4)
            kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
            mask = (cv.dilate(mask.astype("B"), kernel) > 0) & roi
        return support(mask, self.region.shape)


@dataclass
class RegionContrast:
    rules: list[Contrast]

    @classmethod
    def learn(cls, inventory, train, validation):
        reference = inventory.mix.crowd.part
        rules = []
        regions = []
        for i, (mask, _) in enumerate(inventory.materials.parts):
            region = support(mask, reference.shape)
            if np.array_equal(region, reference):
                continue
            core = cv.erode(region[::4, ::4].astype("B"), np.ones((7, 7), "B")) > 0
            if core.any():
                regions.append((i, region, core))
        if not regions:
            return None
        banks = [[] for _ in regions]
        for im in chain(train, validation):
            field = features(im)
            for bank, (_, _, core) in zip(banks, regions, strict=True):
                bank.append(field[core])
        for (i, region, core), bank in zip(regions, banks, strict=True):
            values = np.stack(bank)
            rules.append(
                Contrast(
                    i,
                    region,
                    core,
                    relative(values).min(0),
                    np.percentile(values, 0.1, axis=(0, 1)),
                )
            )
        return cls(rules)

    def predict(self, materials, image, prior):
        for rule in self.rules:
            if not np.array_equal(rule.region, prior):
                continue
            mask, code = materials.parts[rule.index]
            prob = encode(materials.model, patches(image)[None])[0, :, :, code]
            if prob[mask].mean() >= 0.5:
                return rule.refine(features(image))
        return prior
