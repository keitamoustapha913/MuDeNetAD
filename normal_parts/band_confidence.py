"""Learn to rank individual layer proposals using the scores of all views."""

from dataclasses import dataclass

import numpy as np

from .contact_confidence import logistic
from .film import project
from .film_context import VIEWS, BandScore
from .landmark_band import select


def responses(models, values):
    return np.column_stack([models[k].scores(values) for k in VIEWS])


@dataclass
class ProposalScore:
    weights: np.ndarray
    limit: float

    @classmethod
    def learn(cls, samples):
        normal, val, layers, distractors = samples
        x = np.vstack([normal, distractors, layers])
        labels = np.arange(len(x)) >= len(normal) + len(distractors)
        model = cls(logistic(x, labels), 0.0)
        model.limit = float(model.score(np.vstack([normal, val, distractors])).max())
        return model

    def score(self, z):
        return z @ self.weights[:-1] + self.weights[-1]


@dataclass
class BandConfidence:
    models: dict
    readout: ProposalScore
    equal_limit: float

    @classmethod
    def fit(cls, samples, seed):
        models = {k: BandScore.fit(samples, seed, mode=k) for k in VIEWS}
        scores = [responses(models, x) for x in samples]
        return cls(
            models,
            ProposalScore.learn(scores),
            float(np.vstack([scores[0], scores[1], scores[3]]).mean(1).max()),
        )

    def candidates(self, shape, sample):
        if sample is None:
            return {}, {}
        values, poses = sample
        z = responses(self.models, values)
        peaks = {k: float(v) for k, v in zip(VIEWS, z.max(0), strict=True)}
        masks = {
            k: project(shape, poses[i])
            for k, i in zip(VIEWS, z.argmax(0), strict=True)
            if peaks[k] > self.models[k].limit
        }
        out = {}
        fixed = select(peaks, masks)
        if fixed is not None:
            out["fixed"] = fixed
        scores = self.readout.score(z)
        if scores.max() > self.readout.limit:
            out["learned"] = project(shape, poses[scores.argmax()])
        equal = z.mean(1)
        if equal.max() > self.equal_limit:
            out["equal"] = project(shape, poses[equal.argmax()])
        return out, peaks
