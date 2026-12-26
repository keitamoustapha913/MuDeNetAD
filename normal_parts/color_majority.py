"""Resolve competing masks using the extent of high-confidence color evidence."""

from .color_mass_gate import PeakInspector, evidence


def prefer_color(strong, full, quarter):
    return strong and 2 * full > quarter


class MajorityInspector(PeakInspector):
    def predict(self, image):
        primary = self.primary(image)
        if self.colors is None:
            return primary
        _, peak = evidence(self.colors.fields(image), self.colors.limits["1.0"])
        if peak <= 1.5 or (primary.any() and peak <= 2):
            return primary
        masks = self.colors.masks(image)
        color = masks["quarter"]
        if not primary.any() or prefer_color(
            peak > 2, masks["full"].sum(), color.sum()
        ):
            return color
        return primary
