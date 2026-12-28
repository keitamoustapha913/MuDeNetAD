"""Look for a missing section of an otherwise recognizable compact part."""

from dataclasses import dataclass

import numpy as np

from .site_arc_gap import collect, outline, predict_angles


def variation(samples, radii):
    inner, outer = radii
    field = np.abs(np.diff(samples[..., inner:outer], axis=-1)).mean(-1)
    return sum(np.roll(field, offset, -1) for offset in range(-4, 5)) / 9


@dataclass
class ArcTexture:
    limit: float

    @classmethod
    def learn(cls, compact, arc, validation):
        if not len(validation) or arc.radii[1] - arc.radii[0] < 2:
            return None
        _, samples = collect(validation, compact)
        return cls(float(variation(samples, arc.radii).min()))

    def predict(self, compact, arc, image, prior):
        rows, samples = collect([image], compact)
        return self.review(arc, rows[0], samples[0], prior)

    def review(self, arc, rows, samples, prior):
        values = variation(samples, arc.radii)
        scores = np.where(rows[:, 0] > 0, values.min(1), np.inf)
        i = scores.argmin()
        if scores[i] >= self.limit:
            return prior
        logits = predict_angles(arc.net, samples[None, i : i + 1])[0, 0]
        combined = np.where(values[i] < self.limit, 1, logits)
        inner, outer = arc.radii
        mask = outline(prior.shape, rows[i, 1:], combined, (inner - 2, outer + 2))
        if not mask.any() or (prior & mask).any():
            return prior
        return mask
