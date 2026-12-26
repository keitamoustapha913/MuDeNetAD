"""Measure detached material against the learned width of the main path."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .strand import corridor


def parts(mask):
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask.astype("uint8"))
    if len(stats) < 2:
        return None
    main = 1 + int(stats[1:, 4].argmax())
    width = stats[main, 4] / stats[main, 2]
    fragments = []
    if stats[main, 2] >= 0.9 * mask.shape[1]:
        for i, (x, _, w, _, area) in enumerate(stats):
            if i and i != main and x > 0 and x + w < mask.shape[1]:
                fragments.append((i, int(area), float(area / w)))
    return float(width), labels, fragments


@dataclass
class LooseStrand:
    layout: tuple
    turn: int
    limits: dict

    @classmethod
    def learn(cls, train, val, strand):
        if strand is None:
            return None
        widths = []
        largest = 0
        for images in (train, val):
            for image in images:
                region = corridor(image, strand.layout, strand.turn)
                if region is None:
                    continue
                result = parts(region[2])
                if result is None:
                    continue
                width, _, fragments = result
                widths.append(width)
                for _, area, _ in fragments:
                    largest = max(largest, area)
        if not widths:
            return None
        return cls(
            strand.layout,
            strand.turn,
            {"area": largest, "min": min(widths), "max": max(widths)},
        )

    def masks(self, image):
        region = corridor(image, self.layout, self.turn)
        if region is None:
            return {}
        left, _, mask, _ = region
        result = parts(mask)
        if result is None:
            return {}
        _, labels, fragments = result
        candidates = {"area": [], "matched": []}
        for index, area, width in fragments:
            if area > self.limits["area"]:
                candidates["area"].append(index)
                if self.limits["min"] <= width <= self.limits["max"]:
                    candidates["matched"].append(index)
        masks = {}
        for name, ids in candidates.items():
            if ids:
                out = np.zeros(np.rot90(image, self.turn).shape[:2], bool)
                out[:, left : left + mask.shape[1]] = np.isin(labels, ids)
                masks[name] = np.rot90(out, -self.turn)
        return masks
