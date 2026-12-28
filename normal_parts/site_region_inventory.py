"""Look for a recurring inventory inside automatically learned material regions."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .area_landmarks import learn_landmarks
from .site_assortment import Assortment, deviation
from .site_crowd import Crowd, interiorvec, locate
from .site_material_codes import MaterialCodes
from .site_orbit import vacancy
from .site_region_exchange import Exchange
from .site_region_local import LocalPatches
from .site_region_patterns import Patterns


def clean_parts(parts):
    """Remove narrow connections at the scale of the larger patch descriptor."""
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
    result = []
    for mask, code in parts:
        opened = cv.morphologyEx(mask.astype("B"), cv.MORPH_OPEN, kernel) > 0
        result.append((opened if opened.any() else mask, code))
    return result


@dataclass
class RegionInventory:
    materials: MaterialCodes
    mix: Assortment
    patterns: Patterns | None = None
    exchange: Exchange | None = None
    local: LocalPatches | None = None

    @classmethod
    def learn(cls, materials, train, validation, seed):
        with torch.random.fork_rng(devices=[]):
            detector = learn_landmarks(train, seed, refine=True)
            if not hasattr(detector, "radius"):
                return None
            t, v = locate(detector, train), locate(detector, validation)
            parts = clean_parts(materials.parts)
            regions = [
                cv.resize(
                    mask.astype("B"),
                    train.shape[1:3][::-1],
                    interpolation=cv.INTER_NEAREST,
                )
                > 0
                for mask, _ in parts
            ]
            crowd = Crowd.fit(train, validation, regions, detector, t, v)
            if crowd is None:
                return None
            mix = Assortment.fit(crowd, train, validation, t, v, seed)
            if mix is None:
                return None
            refined = MaterialCodes.from_parts(
                materials.model, parts, train, validation
            )
            return cls(refined, mix)

    def review(self, image, masks, points):
        crowd = self.mix.crowd
        region = crowd.part
        active = points[points[:, 2] > crowd.limit]
        k = self.mix.layouts.shape[1]
        prior = masks["material"]
        count = prior
        if len(active) > k:
            count = prior | crowd.options(image, points).get("verified", prior)
        elif len(active) < k and (region & masks["material_whole"]).any():
            missing = vacancy(region, active[:, 1::-1], self.mix.layouts, crowd.radius)
            if missing.any():
                count = (prior & ~region) | missing

        mixed = count
        if len(active) == k:
            x, y = active[:, :2].astype(int).T
            if region[y, x].all():
                features = interiorvec(image, active, crowd.radius).astype("f")
                normalized = (features - self.mix.center) / self.mix.scale
                if (
                    deviation(self.mix.net, normalized, self.mix.expected)
                    > self.mix.healthy
                ):
                    mixed = count | region
        return {**masks, "region_count": count, "region_mix": mixed}

    def options(self, image):
        points = np.column_stack(self.mix.crowd.detector.locate(image))
        masks = self.review(image, self.materials.options(image), points)
        if self.patterns is not None:
            masks["patterns"] = self.patterns.predict(image, masks["region_mix"])
        if self.exchange is not None:
            prior = masks.get("patterns", masks["region_mix"])
            masks["exchange"] = self.exchange.predict(self.materials, image, prior)
        if self.local is not None:
            masks["local"] = self.local.predict(image, masks["exchange"])
        return masks

    def predict(self, image):
        masks = self.options(image)
        if "local" in masks:
            return masks["local"]
        return masks.get("exchange", masks.get("patterns", masks["region_mix"]))
