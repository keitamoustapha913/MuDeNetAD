"""Refine nonempty mobile predictions before the blocked-opening fallback."""

from .bounded_growth import enclosed
from .opening_inspector import OpeningInspector
from .outline_edges import refine


class EdgeInspector(OpeningInspector):
    def predict(self, image):
        previous = self.prior.predict(image)
        if self.route != "mobile":
            return previous
        if previous.any():
            return enclosed(previous, refine(image, previous, 7), 7)
        if self.opening is None:
            return previous
        return self.opening.masks(image).get("majority_max", previous)
