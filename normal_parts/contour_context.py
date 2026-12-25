"""Refine boundaries of mobile masks using synthetic contour perturbations."""

from dataclasses import dataclass

import torch

from .mask_denoising import alternatives
from .mask_denoising import train as train_contour
from .verified_pair import VerifiedPair


@dataclass
class ContourContext:
    prior: VerifiedPair
    net: torch.nn.Module | None = None

    @classmethod
    def learn(cls, train, val, seed=42):
        prior = VerifiedPair.learn(train, val, seed)
        if prior.check is None:
            return cls(prior)
        with torch.random.fork_rng(devices=[]):
            net = train_contour(train, seed)
        return cls(prior, net)

    def masks(self, image):
        prior = self.prior.predict(image)
        outputs = {"prior": prior}
        if self.net is not None:
            outputs.update(alternatives(self.net, image, prior))
        return outputs

    def predict(self, image):
        masks = self.masks(image)
        return masks.get("combined", masks["prior"])
