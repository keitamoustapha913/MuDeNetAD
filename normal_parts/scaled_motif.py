"""Look for smaller copies after explaining the normal motif population."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .motif_surplus import footprint, locate, scan


@dataclass
class ScaledMotif:
    types: object
    limits: dict

    def proposals(self, image):
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        template = self.types.template
        points = locate(gray, template, self.types.search.count)
        widths = range(len(template) // 2, len(template) - 4, 4)
        score, point, width = scan(gray, template, points, widths)
        area = footprint(gray.shape, template, point, width)
        return score, area

    @classmethod
    def learn(cls, types, train, val):
        if types is None:
            return None
        model = cls(types, {})
        for key, images in (("validation", val), ("training", train)):
            model.limits[key] = max(model.proposals(im)[0] for im in images)
        return model

    def masks(self, image):
        score, area = self.proposals(image)
        blank = np.zeros_like(area)
        return {
            "validation": area if score > self.limits["validation"] else blank,
            "both": area if score > max(self.limits.values()) else blank,
        }

    def refine(self, image, prior):
        if prior.any():
            return prior
        return self.masks(image)["both"]
