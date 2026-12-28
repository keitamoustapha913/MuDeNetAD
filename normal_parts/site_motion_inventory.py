"""Use learned motion groups when the other inventory representations decline."""

from dataclasses import dataclass

import numpy as np
import torch

from localization_metrics import BIN

from .detector import Detector, UnstableForeground
from .relative import interior


@dataclass
class MotionInventory:
    detector: Detector

    @classmethod
    def learn(
        cls,
        train,
        validation,
        seed,
        *,
        foreground=False,
        motion_interior=False,
        motion_context=False,
        motion_frame=False,
    ):
        if len(train) < 8 or not len(validation):
            return None
        with torch.random.fork_rng(devices=[]):
            try:
                detector = Detector.fit(train, seed, foreground=foreground)
            except UnstableForeground:
                return None
            if not detector.atlases or detector.context is None:
                return None
            if motion_interior:
                for index in detector.relative:
                    atlas = detector.atlases[index - 1]
                    atlas.interior = interior(atlas.support)
            if motion_frame:
                for index, motion in detector.relative.items():
                    detector.atlases[index - 1].footprint = motion.footprint
            detector.calibrate(validation, variant_limits=motion_context)
            detector.resolve_variant = True
        return cls(detector)

    def predict(self, image):
        scores, _ = self.detector.predict(image)
        return np.rint(scores * 255) >= BIN
