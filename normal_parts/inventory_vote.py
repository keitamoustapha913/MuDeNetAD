"""Confirm shortages across independently fitted movement regions and texture models."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch

from .mobile_parts import movement_region
from .mobile_scan import fit_density, masses, stable
from .residual_inventory import calibrate, profile


def majority(regions):
    if len(regions) != 3 or any(r is None for r in regions):
        return None
    a, b, c = regions
    return (a & b) | (b & c) | (a & c)


@dataclass
class TextureCount:
    texture: torch.nn.Module
    region: np.ndarray
    index: int
    radius: int
    minimum: int
    outside: int

    @classmethod
    def learn(cls, train, val, points, held, region, radius, seed):
        texture = fit_density(train, points, seed, region, radius)
        if texture is None:
            return None
        values = masses(texture, val, region)
        index = stable(values)
        scan = SimpleNamespace(texture=texture, region=region, index=index)
        profiles = np.stack(
            [profile(scan, im, pt) for im, pt in zip(val, held, strict=True)]
        )
        limits = calibrate(profiles)
        if limits is None:
            return None
        return cls(
            texture, region, index, limits[0], int(values[:, index].min()), limits[1]
        )

    def measure(self, image, point):
        active = profile(self, image, point)[1]
        return int(active.sum()), int(active[self.radius :].sum())

    def shortage(self, counts):
        return counts[0] < self.minimum or counts[1] < self.outside


@dataclass
class InventoryVote:
    models: list
    areas: list

    @classmethod
    def learn(cls, train, val, rows, seed):
        points = rows["train"][:, :-1, :2]
        radius = float(rows["radius"]) * max(train.shape[1:3]) / 96
        with torch.random.fork_rng(devices=[]):
            regions = [
                movement_region(train, points, radius, seed + j) for j in range(3)
            ]
            region = majority(regions)
            if region is None or not region.any():
                return None
            models = [
                TextureCount.learn(
                    train, val, points, rows["val"][:, 0, :2], region, radius, seed + j
                )
                for j in range(3)
            ]
        if any(m is None for m in models):
            return None
        return cls(models, [int(r.sum()) for r in regions])

    def votes(self, image, row):
        return [model.shortage(model.measure(image, row[0])) for model in self.models]


def accepts(raw_weak, rotated_weak, already_missing, votes):
    """Confirm additional shortages without replacing earlier count alarms."""
    return (raw_weak or rotated_weak) and not already_missing and sum(votes) >= 2


@dataclass
class VoteDetector:
    prior: object
    vote: InventoryVote | None
    space: object = None

    @classmethod
    def learn(cls, train, val, seed=42):
        from .free_space import FreeSpace
        from .residual_inventory import ResidualDetector

        prior = ResidualDetector.learn(train, val, seed)
        if prior.inventory is None:
            return cls(prior, None)
        detector = prior.inventory.detector
        rows = {"radius": getattr(detector, "radius", 3)}
        for part, images in (("train", train), ("val", val)):
            rows[part] = np.stack(
                [np.column_stack(detector.locate(im)) for im in images]
            )
        vote = InventoryVote.learn(train, val, rows, seed)
        if vote is None:
            return cls(prior, None)
        radius = float(rows["radius"]) * max(train.shape[1:3]) / 96
        space = FreeSpace.learn(
            train, SimpleNamespace(region=vote.models[0].region, radius=radius), seed
        )
        return cls(prior, vote, space)

    def predict(self, image):
        if self.vote is None or self.space is None:
            return self.prior.predict(image)
        inventory = self.prior.inventory
        row = np.column_stack(inventory.detector.locate(image))
        raw = row[-2, 2] < inventory.scan.limits[0]
        counts = inventory.evaluate(image, row)
        rotated = counts is not None
        known = rotated and (
            counts[0] < inventory.scan.limits[3] or counts[1] < inventory.minimum
        )
        if known or not (raw or rotated):
            return self.prior.predict(image)
        if accepts(raw, rotated, known, self.vote.votes(image, row)):
            mask = self.space.predict(image)
            if mask.any():
                return mask
        return self.prior.predict(image)
