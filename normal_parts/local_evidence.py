"""Check the size and strength of local damage against intact parts."""

from dataclasses import dataclass

import cv2 as cv

from .aligned_types import inputs
from .mobile_surface import MobileSurface, raw
from .patch_break import align, patches


def observation(surface, image):
    """Repeat the candidate selection used for a local damage alert."""
    mobile = surface.mobile
    points = mobile.locate(image)
    scores = raw(surface.local, image, points[:-1])
    energy = MobileSurface.strength(scores)
    j = int(energy.argmax())
    if energy[j] <= surface.local_limit or points[j, 2] < mobile.floor:
        return None
    net = mobile.completion
    tiles, _ = align(patches([image], [points]), net.template)
    _, context = net.measure(inputs(tiles, len(tiles)))
    kind = int(context[0, j].argmax())
    area = int((cv.resize(scores[j], (64, 64)) > 0).sum())
    return kind, float(energy[j]), area


@dataclass
class LocalEvidence:
    references: list

    @classmethod
    def learn(cls, surface, train):
        # The local cutoff is already the validation maximum. Only a
        # training response above it could dominate a subsequent alert.
        return cls([row for im in train if (row := observation(surface, im))])

    def explains(self, candidate, *, contextual=True):
        if candidate is None:
            return False
        kind, energy, area = candidate
        return any(
            (not contextual or kind == label) and energy <= peak and area <= size
            for label, peak, size in self.references
        )
