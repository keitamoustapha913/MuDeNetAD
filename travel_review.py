"""Refine broad mobile inventory alarms without requiring a rectangular support mask."""

from dataclasses import dataclass
from typing import Protocol

import cv2 as cv
import torch
from torch import nn

from normal_parts import mobile_counts as mobile
from travel_support import Support, discover
from vacant_area import train


class SpatialModel(Protocol):
    def maps(self, image): ...


@dataclass
class TravelReview:
    support: SpatialModel
    occupancy: nn.Module
    largest_fraction: float
    default_level: str = "0.001"

    @classmethod
    def fit(cls, images, seed):
        rows = discover(images)
        if rows is None:
            return None
        return cls(
            Support.learn(rows, seed),
            train(rows, seed),
            max(float(m.mean()) for _, m in rows),
        )

    @classmethod
    def from_rows(cls, rows, seed, support, level):
        return cls(
            support, train(rows, seed), max(float(m.mean()) for _, m in rows), level
        )

    @torch.no_grad()
    def occupied(self, image):
        x = torch.from_numpy(mobile.gray_image(image)).float() / 127.5 - 1
        field = self.occupancy(x[None, None])[0, 0].sigmoid().numpy()
        return cv.resize(field, image.shape[1::-1]) > 0.5

    def options(self, image, area):
        if area <= self.largest_fraction * image.shape[0] * image.shape[1]:
            return {}
        fields = self.support.maps(image)
        occupied = self.occupied(image)
        return {k: m & ~occupied for k, m in fields.items()}

    def predict(self, image, prior, level=None):
        choices = self.options(image, int(prior.sum()))
        return (
            choices[self.default_level if level is None else level]
            if choices
            else prior
        )
