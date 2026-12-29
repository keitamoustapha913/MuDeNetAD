"""Calibrate component counts on the same groups eligible for inspection."""

from dataclasses import dataclass

import numpy as np
import torch

from .site_crowd import interiorvec, locate


def eligible(group, points):
    active = points[points[:, 2] > group.crowd.limit]
    if len(active) != group.layouts.shape[1]:
        return None
    x, y = active[:, :2].astype(int).T
    return active if group.crowd.part[y, x].all() else None


@torch.no_grad()
def count(group, image, active):
    features = interiorvec(image, active, group.crowd.radius).astype("f")
    normalized = (features - group.center) / group.scale
    votes = group.net(torch.from_numpy(normalized)).sigmoid()
    return int(votes.sum().round().item())


@dataclass
class MixRange:
    lower: int
    upper: int

    @classmethod
    def learn(cls, group, train, validation):
        bounds = []
        for images in (train, validation):
            if not len(images):
                return None
            rows = locate(group.crowd.detector, images)
            counts = [
                count(group, image, active)
                for image, row in zip(images, rows, strict=True)
                if (active := eligible(group, row)) is not None
            ]
            if not counts:
                return None
            bounds.extend(counts)
        return cls(min(bounds), max(bounds))

    def predict(self, group, image, prior):
        if prior.any():
            return prior
        points = np.column_stack(group.crowd.detector.locate(image))
        active = eligible(group, points)
        if active is None:
            return prior
        value = count(group, image, active)
        if self.lower <= value <= self.upper:
            return prior
        return group.crowd.part.copy()
