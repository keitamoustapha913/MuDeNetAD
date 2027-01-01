"""Check visible pairs independently of the count alarm."""

from dataclasses import dataclass

import numpy as np

from context_census_review import inspect
from context_surplus_roles import RoleReview
from normal_parts.motif_space import match_lengths


def eligible(values, cutoff):
    return len(values) == 2 and all(score > cutoff for score, _, _ in values)


@dataclass(frozen=True)
class Extent:
    cutoff: float
    lengths: np.ndarray
    tolerance: float
    min_length: float
    min_width: float

    @classmethod
    def calibrate(cls, cutoff, centers, valid):
        pairs = [a for a in valid if eligible(a, cutoff)]
        if not pairs:
            return None
        dims = np.asarray(pairs)[:, :, 1:]
        return cls(
            cutoff,
            np.asarray(centers)[:, 0].copy(),
            float(np.median(np.asarray(centers)[:, 1])) / 2,
            *dims.min(axis=(0, 1)),
        )

    def route(self, values):
        if not eligible(values, self.cutoff):
            return None
        lengths = np.array([a[1] for a in values])
        targets = match_lengths(lengths, self.lengths, self.tolerance)
        short = lengths + self.tolerance < targets
        if not short.any():
            return None
        # A thin remnant within the healthy length range can lack its wide end.
        # Avoid extrapolating the width floor to smaller, unseen sizes.
        reverse = any(
            flag and length >= self.min_length and width < self.min_width
            for flag, (_, length, width) in zip(short, values, strict=True)
        )
        return "matched_reverse" if reverse else "matched_forward"


class ExtentReview:
    def __init__(self, review, rule):
        self.review = review
        self.rule = rule

    @classmethod
    def learn(cls, train, valid):
        review = RoleReview.learn(train, valid)
        if review is None:
            return None
        rule = Extent.calibrate(
            review.detector.limits["net"],
            review.centers,
            [inspect(review, im)[0] for im in valid],
        )
        return cls(review, rule) if rule else None

    def refine(self, im, prior):
        if prior.any():
            return prior
        values, masks = inspect(self.review, im)
        key = self.rule.route(values)
        return masks[key] if key else prior
