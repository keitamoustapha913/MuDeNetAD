"""Check all learned spatial roles independently of the detected part count."""

from dataclasses import dataclass

import numpy as np

from .center_evidence import CenterEvidence, grid_targets
from .crop_evidence import window
from .frame_offset import FrameOffset
from .landmark_targets import correspondence
from .vacancy import descriptors


@dataclass
class RoleScan:
    vacancy: object
    frame: FrameOffset
    centers: np.ndarray
    evidence: CenterEvidence | None = None

    def sample(self, image, offset=None):
        positions = self.centers + (
            self.frame.estimate(image) if offset is None else offset
        )
        field = self.vacancy.score(descriptors(image))
        samples = np.stack(
            [window(self.vacancy, field, p, image.shape[:2]) for p in positions]
        )
        return positions, samples

    @classmethod
    def fit(cls, vacancy, train, rows, seed):
        ordered = correspondence(rows[:, :-1, :2])
        model = cls(vacancy, FrameOffset.learn(train), ordered.mean(0))
        positions, samples = map(
            np.stack, zip(*(model.sample(image) for image in train), strict=True)
        )
        targets = grid_targets(vacancy.coords, ordered - positions)
        model.evidence = CenterEvidence.fit(
            np.concatenate(samples), targets, len(model.centers), seed
        )
        return model

    def inspect(self, image, offset=None):
        positions, samples = self.sample(image, offset)
        scores = [
            self.evidence.scores(sample, role) for role, sample in enumerate(samples)
        ]
        return positions, {
            key: np.array([row[key] for row in scores]) for key in scores[0]
        }

    def calibrate(self, validation):
        limits = {}
        for image in validation:
            for key, values in self.inspect(image)[1].items():
                limits[key] = min(limits.get(key, np.inf), float(values.min()))
        if not limits:
            raise ValueError("Expected normal validation images")
        return limits

    def masks(self, image, limits, *, offset=None):
        positions, scores = self.inspect(image, offset)
        masks = {}
        output = {}
        for key, threshold in limits.items():
            roles = np.flatnonzero(scores[key] < threshold)
            result = np.zeros(image.shape[:2], bool)
            for i in roles:
                if i not in masks:
                    masks[i] = self.vacancy.project(
                        image.shape[:2], positions[i], self.vacancy.masks[i]
                    )
                result |= masks[i]
            output[key] = result, roles.tolist()
        return output
