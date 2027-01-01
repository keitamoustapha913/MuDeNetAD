"""Check whether two proposed pieces claim the same material."""

import cv2 as cv
import torch

from .shared_residual_labels import quality
from .shared_residual_lengths import Lengths, confidence, fit


def separate(matches, lengths):
    # Use the same strip width as the endpoint localization.
    boxes = [
        (tuple(c), (float(lengths[j]), 6.0), float(angle))
        for _, j, c, angle, _ in matches
    ]
    _, polygon = cv.rotatedRectangleIntersection(*boxes)
    if polygon is None:
        return 1.0
    fraction = cv.contourArea(polygon) / min(w * h for _, (w, h), _ in boxes)
    return max(0.0, 1.0 - fraction)


class Overlap(Lengths):
    methods = ("prior", "templates", "original", "appearance", "separate", "agreement")

    def train_review(self, x, y, train, seed, matches):
        self.nets["original"] = fit(x[:train], y[:train], seed)
        scores = confidence(self.nets["original"], x, y)
        self.bounds = {
            key: float(v.max()) for key, v in self.scores(scores, matches).items()
        }

    def scores(self, s, matches):
        return {
            "original": s,
            "appearance": s * torch.tensor([quality(d) for d in matches]),
            "separate": s * torch.tensor([separate(d, self.lengths) for d in matches]),
        }

    def accepted(self, d, x, y):
        scores = self.scores(confidence(self.nets["original"], x, y), [d])
        accepted = {key for key, v in scores.items() if v.item() > self.bounds[key]}
        if "original" in accepted or {"appearance", "separate"} <= accepted:
            accepted.add("agreement")
        return accepted
