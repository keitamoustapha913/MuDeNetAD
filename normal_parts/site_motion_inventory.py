"""Use learned motion groups when the other inventory representations decline."""

from dataclasses import dataclass

import numpy as np
import torch

from localization_metrics import BIN

from .detector import Detector, UnstableForeground


@dataclass
class MotionInventory:
    detector: Detector

    @classmethod
    def learn(cls, train, validation, seed):
        if len(train) < 8 or not len(validation):
            return None
        with torch.random.fork_rng(devices=[]):
            try:
                detector = Detector.fit(train, seed)
            except UnstableForeground:
                return None
            if not detector.atlases or detector.context is None:
                return None
            detector.calibrate(validation)
            detector.resolve_variant = True
        return cls(detector)

    def predict(self, image):
        scores, _ = self.detector.predict(image)
        return np.rint(scores * 255) >= BIN
