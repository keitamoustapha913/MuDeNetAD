"""Reposition an existing vacancy using the other components in a learned region."""

from dataclasses import dataclass

import numpy as np

from .shared_completion import LayoutAttention, LayoutMemory


def replace_vacancy(area, center, proposal, limits):
    """Confirm absence at both the ordinary and conditional positions."""
    return area > 0 and center < limits[0] and proposal < limits[1]


@dataclass
class ContextualVacancy:
    prior: object
    detector: object = None
    vacancy: object = None
    memory: LayoutMemory | None = None
    attention: LayoutAttention | None = None
    limits: tuple | None = None

    @classmethod
    def learn(cls, train, val, attention, seed=42):
        from .component_context import ComponentContext
        from .landmark_band import BandDetector

        prior = BandDetector.learn(train, val, seed)
        stage = prior
        while not isinstance(stage, ComponentContext):
            stage = stage.prior
        scan = stage.logical
        if scan.route != "regions" or scan.inventory is None:
            return cls(prior)
        return cls.attach(
            prior, scan.detector, scan.inventory.vacancy, train, val, attention
        )

    @classmethod
    def attach(cls, prior, detector, vacancy, train, val, attention):
        points = np.stack([detector.locate(im)[0][:-1] for im in train])
        model = cls(prior, detector, vacancy, LayoutMemory.learn(points), attention)
        scores = []
        for im in val:
            row = np.column_stack(detector.locate(im))
            scores.append(model.propose(im, row)[0])
        model.limits = tuple(np.min(scores, axis=0))
        return model

    def propose(self, image, row):
        query = self.memory.query(row[None, :-2, :2])
        predicted = self.attention.predict(query)[0]
        scores = []
        for center in (query.centers[0], predicted):
            role = np.linalg.norm(self.memory.centers - center, axis=1).argmin()
            _, mask, values = self.vacancy.sample_at(image, center, role)
            scores.append(float(np.quantile(values, 0.95)))
        return scores, self.vacancy.project(image.shape[:2], predicted, mask)

    def predict(self, image):
        before = self.prior.predict(image)
        if self.memory is None or not before.any():
            return before
        row = np.column_stack(self.detector.locate(image))
        if (row[:, 2] >= self.vacancy.threshold).sum() != len(self.memory.centers) - 1:
            return before
        scores, proposal = self.propose(image, row)
        return (
            proposal if replace_vacancy(before.sum(), *scores, self.limits) else before
        )
