"""Find translucent layers on components located by the shared landmark network."""

from dataclasses import dataclass

import numpy as np

from .film import project
from .film_context import VIEWS, BandScore, agreement, examples, observe
from .landmark_offset import LandmarkOffset
from .shared_offset import Reference, SharedOffset, ShiftNet


def positions(row, radius):
    """Drop the extra peak beyond the learned count and skip nonpositive logits."""
    points = row[:-1]
    points = points[points[:, 2] > 0, :2]
    if not len(points):
        return None
    return np.column_stack((points, np.full(len(points), radius)))


@dataclass
class ComponentPositions:
    detector: object
    radius: float

    def locate(self, image):
        return positions(np.column_stack(self.detector.locate(image)), self.radius)


@dataclass
class LandmarkBand:
    components: ComponentPositions
    models: dict

    @classmethod
    def learn(cls, components, train, val, seed, *, controls=False):
        samples = examples(components, train, val, seed)
        if samples is None:
            return None
        modes = VIEWS if controls else ("wide", "all")
        return cls(
            components,
            {mode: BandScore.fit(samples, seed, mode=mode) for mode in modes},
        )

    def assess(self, image):
        return self.at_positions(image, self.components.locate(image))

    def at_positions(self, image, rows):
        sample = observe(image, rows)
        if sample is None:
            return {}, {}
        values, poses = sample
        masks, peaks = {}, {}
        for k, model in self.models.items():
            scores = model.scores(values)
            i = scores.argmax()
            peaks[k] = float(scores[i])
            if peaks[k] > model.limit:
                masks[k] = project(image.shape[:2], poses[i])
        vote = agreement(masks)
        if vote is not None:
            masks["vote"] = vote
        return masks, peaks


def select(peaks, masks):
    """Use the full view only when the longer context also gives strong evidence."""
    if all(k in masks and peaks[k] > np.log(19) for k in ("wide", "all")):
        return masks["all"]
    return None


@dataclass
class BandDetector:
    prior: object
    model: LandmarkBand | None = None
    offset: LandmarkOffset | SharedOffset | None = None

    @classmethod
    def learn(cls, train, val, seed=42, *, shift_net: ShiftNet | None = None):
        from .inner_contact import ContactDetector
        from .spot_context import SpotDetector

        prior = ContactDetector.learn(train, val, seed)
        stage = prior
        while not isinstance(stage, SpotDetector):
            stage = stage.prior
        if stage.model is None:
            return cls(prior)
        components = ComponentPositions(stage.detector, stage.model.radius)
        model = LandmarkBand.learn(components, train, val, seed)
        if model is None:
            return cls(prior)
        if shift_net is not None:
            ref = Reference.from_images(components, train)
            return cls(prior, model, SharedOffset(ref, shift_net))
        return cls(prior, model, LandmarkOffset.learn(components, train, seed))

    def predict(self, image):
        before = self.prior.predict(image)
        if self.model is None:
            return before
        if self.offset is None:
            masks, peaks = self.model.assess(image)
            layer = select(peaks, masks)
        else:
            rows = self.model.components.locate(image)
            masks, peaks = self.model.at_positions(image, rows)
            layer = select(peaks, masks)
            if layer is None and rows is not None:
                refined = self.offset.refine(image, rows)
                masks, peaks = self.model.at_positions(image, refined)
                layer = select(peaks, masks)
        return before if layer is None or layer.sum() <= before.sum() else layer
