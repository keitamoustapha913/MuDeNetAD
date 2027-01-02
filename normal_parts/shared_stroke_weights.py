"""Learn stroke score exponents by optimizing overlap after healthy calibration."""

from dataclasses import dataclass
from itertools import chain

import cv2 as cv
import numpy as np
import torch

from . import shared_stroke_rank as stroke


def signals(ranker, candidates):
    """Log coordinates turn the previous product of three signals into a sum."""
    if not candidates:
        return torch.empty((0, 3))
    values = [v for _, v in candidates]
    raw = np.expm1(np.stack(values))
    return torch.from_numpy(
        np.column_stack(
            [
                np.log(raw[:, 6]),
                -np.log(raw[:, 1]),
                -np.logaddexp(0, -ranker.scores(values)),
            ]
        )
    )


@dataclass
class Edits:
    signals: torch.Tensor
    hit: torch.Tensor
    area: torch.Tensor
    index: torch.Tensor
    actual: torch.Tensor

    @classmethod
    def collect(cls, ranker, examples):
        features, hit, area, index, actual = [], [], [], [], []
        for cs, mask in examples:
            # Thin lines can disappear on the stride-two target grid.
            if not mask.any():
                continue
            features.append(signals(ranker, cs))
            for coords, _ in cs:
                hit.append(mask[coords].sum())
                area.append(len(coords[0]))
                index.append(len(actual))
            actual.append(mask.sum())
        return cls(
            torch.cat(features) if features else torch.empty((0, 3)),
            torch.Tensor(hit),
            torch.Tensor(area),
            torch.tensor(index, dtype=torch.long),
            torch.Tensor(actual),
        )

    def dice(self, weights, reference):
        margin = self.signals @ weights - (reference @ weights).max()
        gate = torch.sigmoid(margin / 0.2)

        def total(counts):
            return torch.zeros_like(self.actual).index_add(0, self.index, gate * counts)

        return (200 * total(self.hit) / (self.actual + total(self.area))).mean()


def optimize(samples, reference, penalty=1.0):
    if not len(reference) or not samples.hit.any():
        return torch.ones(3)
    logits = torch.zeros(3, requires_grad=True)
    optimizer = torch.optim.Adam([logits], lr=0.05)
    for _ in range(150):
        weights = 3 * logits.softmax(0)
        loss = penalty * ((weights - 1) ** 2).sum() - samples.dice(weights, reference)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return 3 * logits.detach().softmax(0)


@dataclass
class Weighted:
    base: stroke.Review
    weights: torch.Tensor
    limit: float

    @classmethod
    def calibrate(cls, base, examples, train, valid, penalty=1.0):
        ref = torch.cat([signals(base.ranker, cs) for cs in train])
        weights = optimize(Edits.collect(base.ranker, examples), ref, penalty)
        all_clean = torch.cat([ref, *[signals(base.ranker, cs) for cs in valid]])
        # Use the same row-wise arithmetic here and at inference for exact ties.
        limit = float((all_clean * weights).sum(1).max())
        return cls(base, weights, limit)

    @classmethod
    def learn(cls, net, images, valid, extra, seed):
        if len(images) < 96 or not len(valid):
            return None
        train = [
            stroke.describe(im, stroke.response(net, im)) for im in chain(images, extra)
        ]
        calibration = [stroke.describe(im, stroke.response(net, im)) for im in valid]
        examples = list(stroke.synth(net, images[:96], seed + 1000))
        base = stroke.Review.fit(net, examples, train + calibration, seed)
        if base is None:
            return None
        return cls.calibrate(base, examples, train, calibration)

    def mask(self, cs, shape):
        accept = (signals(self.base.ranker, cs) * self.weights).sum(1) > self.limit
        out = np.zeros(shape, bool)
        for (coords, _), use in zip(cs, accept, strict=True):
            if use:
                out[coords] = True
        return out

    def options(self, image, prior):
        if prior.any():
            return {"joint": prior}
        z = stroke.response(self.base.net, image)
        m = self.mask(stroke.describe(image, z), z.shape)
        return {"joint": cv.resize(m.astype("f"), prior.shape[::-1]) > 0.5}


class Inspector(stroke.Inspector):
    review_type = Weighted
