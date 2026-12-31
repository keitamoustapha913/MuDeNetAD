"""Localize interchangeable instances when one learned count is exceeded."""

from collections import Counter
from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import extent_sets, pose_support
from .length_completion import groups
from .pose_relabel import Relabel
from .pose_shorter import Shorter
from .pose_shortfall import SEEDS, infer


def evidence(expected, row):
    """Both networks must find one additional instance and no shortages."""
    extra = []
    for s in SEEDS:
        counts = Counter(q[0] for q in row[s])
        if expected - counts or sum((counts - expected).values()) != 1:
            return None
        extra.append(next(iter(counts - expected)))
    if extra[0] != extra[1] or extra[0] not in expected:
        return None
    return extra[0], min(q[1] for s in SEEDS for q in row[s])


def profiles(reference, sizes, span):
    """Measure departures from the median thickness on the alignment crop grid."""
    result = []
    for k, template in enumerate(reference):
        x = np.linspace(-0.1, 1.65, template.shape[1]) * min(sizes)
        gray = template[:, (x >= 0) & (x <= sizes[k])]
        _, bright = cv.threshold(gray.astype("B"), 0, 1, cv.THRESH_OTSU)
        widths = cv.medianBlur(bright.sum(0).astype("f")[None], 5)[0]
        pitch = min(sizes) * 0.6 / (len(template) - 1)
        result.append(np.maximum(1, span + (widths - np.median(widths)) * pitch))
    return result


def render(shape, poses, extra, sizes, widths):
    mask = np.zeros(shape, "B")
    profile = widths[extra]
    for k, _, origin, axis, _ in poses:
        if k != extra:
            continue
        center = origin + np.linspace(0, sizes[k], len(profile))[:, None] * axis
        side = profile[:, None] / 2 * axis[::-1] * [1, -1]
        path = np.vstack([center + side, (center - side)[::-1]])
        cv.fillPoly(mask, [np.rint(path).astype("i")], 1)
    return mask > 0


@dataclass
class Surplus:
    revision: object
    expected: Counter
    widths: list
    limit: float
    support: pose_support.Support | None = None
    relabel: Relabel | None = None
    shorter: Shorter | None = None

    @classmethod
    def fit(cls, revision, healthy):
        expected = Counter(revision.model.inventory)
        scores = [v[1] for row in healthy if (v := evidence(expected, row)) is not None]
        widths = profiles(
            revision.direction.reference, revision.model.sizes, revision.model.span
        )
        return cls(revision, expected, widths, max([0.0, *scores]))

    def candidates(self, image, row, *, confirm=True, constant=False):
        result = evidence(self.expected, row)
        if result is None or result[1] <= self.limit:
            return {}
        extra, _ = result
        model = self.revision.model
        if confirm and self.support is None:
            contours = extent_sets.proposals(image, min_ratio=1.65)
            counts = Counter(k for k, _ in groups(contours, model.sizes))
            if counts[extra] != self.expected[extra] + 1:
                return {}
        aligned = pose_support.aligned(self.revision, image, row)
        if confirm and self.support is not None:
            aligned = self.support.classify(image, aligned, model.sizes, model.span)
            if aligned is None or (revised := evidence(self.expected, aligned)) is None:
                return {}
            extra = revised[0]
        widths = self.widths
        if constant:
            widths = [np.full_like(w, model.span) for w in widths]
        masks = {}
        for s, poses in aligned.items():
            masks[s] = render(image.shape[:2], poses, extra, model.sizes, widths)
        return masks

    def predict(self, image, prior, seed, *, exchanges=True, shortage=None):
        row = self.revision.observe(image)
        if shortage is not None:
            prior = infer(row, shortage, image, prior, seed)
        proposal = self.candidates(image, row).get(seed)
        if proposal is not None and proposal.any():
            return proposal
        if exchanges and self.relabel is not None and not prior.any():
            prior = self.relabel.predict(image, row, prior, seed)
        elif exchanges:
            prior = self.revision.predict(image, prior, seed, row=row)
        if exchanges and self.shorter is not None:
            return self.shorter.predict(image, row, prior, seed)
        return prior
