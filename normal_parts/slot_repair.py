"""Follow visible extensions on insertions that resemble a normal component."""

import cv2 as cv
import numpy as np

from .axis_completion import Pose, traces
from .slot_pair import SlotInspector, match


def extension_options(surface, bank, im, mask):
    """Fit the untinted silhouette, then test for a continuation in the image."""
    if not mask.any():
        return 0.0, 0.0, {}
    atlas = surface.model.atlas
    x, y, w, h = cv.boundingRect(np.uint8(mask))
    score, _, pos, axis = match(mask[y : y + h, x : x + w], bank)
    center = np.array(pos) + [x, y]
    view = Pose(center, axis, atlas.size, 0).crop(im, atlas.r)
    strength, offset, _ = traces(atlas, view)
    options = {}
    for key, dy in (("straight", 0), ("visible", offset)):
        tip = np.zeros(mask.shape, "B")
        ends = []
        for d in (atlas.start, atlas.end):
            shift = dy * (d - atlas.start / 2) / (atlas.end - atlas.start / 2)
            point = center + d * axis + shift * axis[::-1] * [-1, 1]
            ends.append(tuple(np.int32(np.rint(point))))
        cv.line(tip, *ends, 1, max(1, round(atlas.size[0] / 2)))
        options[key] = tip > 0
    return score, strength, options


def accept(score, strength, floor, weak, mode="visible"):
    return score >= floor and (mode == "straight" or strength >= 0.75 * weak)


class ExtendedInspector(SlotInspector):
    def insertion(self, im, opts):
        body = opts["softdiffwide"]
        score, strength, lines = extension_options(
            self.surface, self.bank, im, opts["softdiff"]
        )
        if accept(score, strength, self.floor, self.surface.model.weak):
            return body | lines["visible"]
        return body
