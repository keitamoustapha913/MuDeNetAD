"""Fit normal-crop and artificial-wave detectors in the learned movement region."""

from dataclasses import dataclass

import cv2 as cv
import torch

from .mobile_transplant import MobileTransplant
from .mobile_wave import MobileWave


@dataclass
class WeakTexture:
    copied: MobileTransplant
    wave: MobileWave

    @classmethod
    def learn(cls, train, val, region, radius, seed):
        box = cv.boundingRect(region.astype("uint8"))
        with torch.random.fork_rng(devices=[]):
            copied = MobileTransplant.learn(train, val, box, radius, seed)
            wave = MobileWave.learn(train, val, box, radius, seed)
        if copied is None or wave is None:
            return None
        return cls(copied, wave)

    def masks(self, image):
        return {"copy": self.copied.predict(image), "wave": self.wave.predict(image)}

    def refine(self, image, prior):
        if prior.any():
            return prior
        for model in (self.wave, self.copied):
            proposal = model.predict(image)
            if proposal is not None and proposal.any():
                return proposal
        return prior
