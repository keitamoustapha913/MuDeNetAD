"""Find unexplained connected texture using the observed parts for contrast."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .motif_surplus import locate
from .texture_residual import support


def residual(detail, occupied, interior, quantile):
    if not occupied.any():
        return np.zeros_like(interior, dtype=bool)
    threshold = np.quantile(detail[occupied], quantile)
    active = np.uint8((detail > threshold) & interior)
    joined = cv.morphologyEx(active, cv.MORPH_CLOSE, np.ones((7, 7), "uint8"))
    _, labels, stats, _ = cv.connectedComponentsWithStats(joined)
    overlap = np.bincount(labels[occupied], minlength=len(stats))
    areas = stats[:, cv.CC_STAT_AREA]
    keep = overlap < 0.2 * areas
    keep[0] = False
    if not keep.any():
        return np.zeros_like(occupied, dtype=bool)
    return labels == (areas * keep).argmax()


def scores(mask):
    area = int(mask.sum())
    if not area:
        return {"area": 0, "extent": 0.0}
    sides = cv.minAreaRect(cv.findNonZero(np.uint8(mask)))[1]
    return {"area": area, "extent": float(max(sides))}


@dataclass
class ResidualObject:
    detector: object
    length: object
    types: object
    interior: np.ndarray
    limits: dict

    def candidates(self, image):
        row = np.column_stack(self.detector.locate(image))
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        occupied = support(image, row, self.length, local=True) | support(
            image, row, self.length
        )
        coverage = np.uint8(occupied)
        for x, y, _ in locate(gray, self.types.template, self.types.search.count):
            cv.circle(
                coverage, (round(x), round(y)), len(self.types.template) // 2 - 1, 1, -1
            )
        detail = cv.absdiff(gray, cv.GaussianBlur(gray, (9, 9), 2))
        return {
            k: residual(detail, coverage > 0, self.interior, q)
            for k, q in (("median", 0.5), ("upper", 0.75))
        }

    @classmethod
    def learn(cls, detector, length, types, region, val):
        if length is None or length.surplus is None or types is None:
            return None
        interior = cv.erode(np.uint8(region), np.ones((25, 25), "uint8")) > 0
        model = cls(detector, length, types, interior, {})
        for im in val:
            for key, mask in model.candidates(im).items():
                for kind, value in scores(mask).items():
                    name = key + "_" + kind
                    model.limits[name] = max(model.limits.get(name, 0), value)
        return model

    def masks(self, image):
        results = {}
        blank = np.zeros(image.shape[:2], bool)
        for key, mask in self.candidates(image).items():
            values = scores(mask)
            area = values["area"] > self.limits[key + "_area"]
            extent = values["extent"] > self.limits[key + "_extent"]
            for method, accept in (
                ("area", area),
                ("extent", extent),
                ("joint", area and extent),
            ):
                name = key + "_" + method
                results[name] = mask if accept else blank
                results[name + "_expanded"] = (
                    cv.dilate(
                        np.uint8(mask),
                        cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5)),
                    )
                    > 0
                    if accept
                    else blank
                )
        return results

    def refine(self, image, prior):
        if prior.any():
            return prior
        proposals = self.masks(image)
        if proposals["upper_extent"].any():
            return prior
        return proposals["upper_area_expanded"]
