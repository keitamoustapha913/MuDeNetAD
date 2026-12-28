"""Look for unexpected texture inside the learned range of moving parts."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .mobile_wave import MobileWave


@dataclass
class WaveReview:
    names = ("wave_dim", "wave_open", "wave_range")
    modes = (*names, "wave_conditional")
    model: MobileWave
    dim_limit: float | None = None

    @classmethod
    def learn(cls, area, train, val, seed):
        if area is None or not len(train) or not len(val):
            return None
        return cls.from_region(area.inv.region, area.inv.pop.radius, train, val, seed)

    @classmethod
    def from_region(cls, region, radius, train, val, seed):
        if not len(train) or not len(val):
            return None
        box = cv.boundingRect(region.astype("B"))
        with torch.random.fork_rng(devices=[]):
            model = MobileWave.learn(train, val, box, 2 * radius, seed)
        return cls(model) if model is not None else None

    def options(self, im, prior):
        if prior.any():
            return [prior] * len(self.names)
        score, (x, y), logits = self.model.response(im)
        if score <= self.model.limit:
            return [prior] * len(self.names)
        mask = self.model.segment(im, x, y, logits)
        if mask is None:
            return [prior] * len(self.names)
        brightness = np.median(cv.cvtColor(im, cv.COLOR_BGR2GRAY)[mask])
        return [
            mask if brightness < self.model.brightness else prior,
            mask,
            mask if brightness <= self.model.max_median else prior,
        ]

    def calibrate_dim(self, validation):
        """Guard a sparse dark subset against low scores on background texture."""
        scores = []
        dark = []
        for image in validation:
            score, (x, y), logits = self.model.response(image)
            if score <= 0:
                continue
            mask = self.model.segment(image, x, y, logits)
            if mask is None:
                continue
            scores.append(score)
            if (
                np.median(cv.cvtColor(image, cv.COLOR_BGR2GRAY)[mask])
                < self.model.brightness
            ):
                dark.append(score)
        self.dim_limit = (
            max(max(dark), float(np.percentile(scores, 95)))
            if dark
            else self.model.limit
        )

    def predict(self, image, prior, mode):
        if mode in self.names:
            return self.options(image, prior)[self.names.index(mode)]
        if mode != "wave_conditional" or self.dim_limit is None:
            raise ValueError("Expected a calibrated wave mode")
        if prior.any():
            return prior
        score, (x, y), logits = self.model.response(image)
        if score <= self.dim_limit:
            return prior
        mask = self.model.segment(image, x, y, logits)
        if mask is None:
            return prior
        brightness = np.median(cv.cvtColor(image, cv.COLOR_BGR2GRAY)[mask])
        if brightness < self.model.brightness or score > 1.5 * self.model.limit:
            return mask
        return prior
