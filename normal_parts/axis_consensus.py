"""Measure whether a proposed repair persists under small changes of pose."""

from dataclasses import dataclass

import numpy as np
import torch

from .axis_balance import AxisBalance, outline
from .axis_rank import options
from .paired_extent import adjust, lengths


def common_intervals(predictions, width):
    active = np.ones((2, width), bool)
    for repairs in predictions:
        mask = np.zeros_like(active)
        for i, start, end in repairs:
            mask[i, start:end] = True
        active &= mask
    result = []
    for i, mask in enumerate(active):
        edges = np.flatnonzero(np.diff(np.r_[0, mask, 0]))
        result.extend((i, int(a), int(b)) for a, b in edges.reshape(-1, 2))
    return result


@torch.no_grad()
def measure(axis, image, row):
    x, views, grid = options(image, row, axis.pose.radius, axis.bounds[0])
    scores = (axis.rank(x) + axis.rank(x.flip(-2))).numpy()
    choice = scores.argmax(1)
    # Two angular steps either side of the learned peak.
    angles = (choice[None, :] + np.arange(-2, 3)[:, None]) % scores.shape[1]
    obs = lengths(axis.endpoint, views[np.arange(2), angles])
    predictions = [axis.learned["joint"].intervals(pair) for pair in obs]
    common = common_intervals(predictions, views.shape[-1])
    index = np.arange(2), choice
    refined = adjust(views[index], grid[index], obs[2])
    return scores.max(1), common, predictions[2], refined, obs


@dataclass
class AxisConsensus:
    axis: AxisBalance
    floor: float
    limit: int

    @classmethod
    def learn(cls, train, val, rows, seed):
        axis = AxisBalance.learn(train, val, rows, seed)
        if axis is None:
            return None
        held = [
            measure(axis, im, row) for im, row in zip(val, rows["val"], strict=True)
        ]
        floor = min(float(scores.min()) for scores, _, _, _, _ in held)
        limit = max(
            (b - a for _, common, _, _, _ in held for i, a, b in common), default=0
        )
        return cls(axis, floor, limit)

    def masks(self, image, row):
        scores, common, original, grid, obs = measure(self.axis, image, row)

        def project(repairs):
            return outline(image.shape[:2], grid, self.axis.bounds, repairs)

        supported = [(i, a, b) for i, a, b in common if scores[i] >= self.floor]
        strong = [(i, a, b) for i, a, b in supported if b - a > self.limit]
        stable = [
            (i, a, b) for i, a, b in strong if np.ptp(obs[:, i]) <= self.axis.tolerance
        ]
        short = [
            (i, a, b)
            for i, a, b in stable
            if obs[:, i].max() < self.axis.expected.min() - self.axis.tolerance
        ]
        return {
            "single": project(original),
            "common": project(common),
            "supported": project(supported),
            "calibrated": project(strong),
            "stable": project(stable),
            "short": project(short),
        }


@dataclass
class ConsensusContext:
    """Apply the same normal-fit route and preserve prior nonempty masks."""

    prior: object
    detector: object = None
    consensus: AxisConsensus | None = None

    @classmethod
    def learn(cls, train, val, seed=42):
        from .evidence_context import EvidenceContext

        prior = EvidenceContext.learn(train, val, seed)
        if prior.local is None:
            return cls(prior)
        mobile = prior.prior.prior.prior.prior.prior.predictor
        detector = mobile.logical.detector
        rows = {"radius": getattr(detector, "radius", 3)}
        for name, images in (("train", train), ("val", val)):
            rows[name] = np.stack(
                [np.column_stack(detector.locate(im)) for im in images]
            )
        return cls(prior, detector, AxisConsensus.learn(train, val, rows, seed))

    def predict(self, image):
        mask = self.prior.predict(image)
        if self.consensus is None or mask.any():
            return mask
        row = np.column_stack(self.detector.locate(image))
        return self.consensus.masks(image, row)["short"]
