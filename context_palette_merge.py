"""Review overlapping anomaly maps with color support at the original pixel scale."""

import numpy as np

from context_density import project
from context_palette import PaletteReview, field


def refine(original, color, prefer):
    if not color.any():
        return original
    if not original.any() or prefer == "color":
        return color
    if (
        prefer == "smaller"
        and color.sum() < original.sum()
        and (original & color).any()
    ):
        return color
    return original


class ColorSupport(PaletteReview):
    def __init__(self, train, valid, seed):
        super().__init__(train, valid, seed)
        self.level = float(np.quantile(np.stack([self.raw(x) for x in valid]), 0.995))

    def raw(self, image):
        b, g, r = np.moveaxis(image >> 2, -1, 0)
        return self.table[b, g, r]

    def outlines(self, image, shape):
        mask = self.predict(image, shape)
        if not mask.any():
            return mask, mask, mask
        raw = self.raw(image)
        full = mask & project(raw > self.level, shape)
        interior = mask & project(field(self.table, image) > self.peak, shape)
        return mask, full, interior


class PalettePriority:
    """Use the color-supported outline when available."""

    def __init__(self, inspector, support):
        self.inspector = inspector
        self.support = support

    def predict(self, image, output_shape):
        _, raw, _ = self.support.outlines(image, output_shape)
        if raw.any():
            return raw
        return self.inspector.predict(image, output_shape)
