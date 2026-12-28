"""Recheck a disputed length union against independently realigned pairs."""

from dataclasses import dataclass

import numpy as np

from .site_recheck import compare, directions
from .site_twin import Twin


def confirmed(counts):
    """Require a normal pair in three rotations and no evidence of a third part."""
    votes = 0
    for i, count in enumerate(counts):
        if count > 2:
            return False
        votes += int(count == 2)
        if i + 1 - votes > 1:
            return False
    return votes >= 3


def eligible(masks, prior):
    return (
        prior.any()
        and not masks["matched"].any()
        and masks["envelope"] is masks["missing"]
        and np.array_equal(prior, masks["union"])
        and np.array_equal(prior, masks["turns"])
    )


@dataclass
class TurnReview:
    twin: Twin

    @classmethod
    def learn(cls, span, train, seed):
        twin = Twin.learn(span, train, seed)
        if twin is None or twin.head[2] >= min(span.limits[0]):
            return None
        return cls(twin)

    def counts(self, image, records):
        for turn, (scores, _, grid) in enumerate(records):
            view = np.ascontiguousarray(np.rot90(image, turn))
            # Both searches reuse the same angular crops. Prefer the whole
            # template and retain a third-part veto from either direction.
            profile, whole = [
                compare(self.twin, view.shape[:2], scores, *row)
                for row in directions(self.twin, view, grid)
            ]
            yield 3 if profile > 2 else whole

    def predict(self, image, prior, masks, records):
        if (
            len(records) == 4
            and eligible(masks, prior)
            and confirmed(self.counts(image, records))
        ):
            return np.zeros_like(prior)
        return prior
