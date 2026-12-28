"""Combine movable contents with expected stationary details from healthy images."""

from dataclasses import dataclass
from itertools import chain

import numpy as np

from .peak_set import discover
from .site_center_field import PopulationMap, teacher
from .site_persistent_detail import (
    NeuralDetail,
    Reference,
    calibrate_neural,
    unexplained,
)
from .site_stable_mass import StableMass, bins


def positions(train, validation, pop):
    points = np.stack([teacher(im, pop)[: pop.count, 1:] for im in train])
    val = np.stack([teacher(im, pop) for im in validation])
    return PopulationMap.learn(train.shape[1:3], pop, points, val).positions


@dataclass
class VisibleInventory:
    mass: StableMass
    detail: NeuralDetail

    @classmethod
    def learn(cls, train, validation, seed):
        """Return None if recurring stationary sites cannot be established."""
        pop = discover(train[::12])
        if pop.separation <= 1:
            return None
        centers = positions(train, validation, pop)
        if centers is None:
            return None
        mass = StableMass.learn(train, centers, seed)
        ref, frames = Reference.learn(train)
        detail = NeuralDetail.learn(ref, frames, seed)
        calibrate_neural([detail], chain(train, validation))
        return cls(mass, detail)

    @classmethod
    def learn_from_mass(cls, train, validation, seed, *, table=None):
        """Learn positions from changing material without geometric peak targets."""
        from .site_mass_geometry import Geometry, alignment

        geometry = Geometry.learn(train, seed, table=table)
        if geometry is None:
            return None
        centers = geometry.refine(train, borders=True)
        if alignment(validation, centers) < 0.99:
            return None
        mass = StableMass.learn(train, centers, seed)
        if any(mass.predict(image).any() for image in validation):
            return None
        ref, frames = Reference.learn(train)
        detail = NeuralDetail.learn(ref, frames, seed)
        calibrate_neural([detail], chain(train, validation))
        return cls(mass, detail)

    def filter_detail(self, image, mask):
        if not mask.any():
            return mask
        contents = self.mass.weights[bins(image)] >= self.mass.threshold
        return unexplained(mask, contents)

    def predict(self, image):
        prior = self.mass.predict(image)
        if prior.any():
            return prior
        return self.filter_detail(image, self.detail.predict(image, prior))
