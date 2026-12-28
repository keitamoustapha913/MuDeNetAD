"""Look for unexpected texture inside the learned range of moving parts."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .mobile_wave import MobileWave


@dataclass
class WaveReview:
    names = ("wave_dim", "wave_open", "wave_range")
    model: MobileWave

    @classmethod
    def learn(cls, area, train, val, seed):
        if area is None or not len(train) or not len(val):
            return None
        box = cv.boundingRect(area.inv.region.astype("B"))
        with torch.random.fork_rng(devices=[]):
            model = MobileWave.learn(train, val, box, 2 * area.inv.pop.radius, seed)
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
