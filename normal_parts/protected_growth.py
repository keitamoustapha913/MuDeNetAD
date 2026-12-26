"""Preserve an independently supported expansion when the gap check disagrees."""

from .gap_inspector import GapInspector


class ProtectedGrowth(GapInspector):
    def predict(self, image):
        original = self.prior.prior.predict(image)
        expanded = self.prior.refine(image, original)
        if expanded.sum() > original.sum():
            return expanded
        return self.refine(image, original)
