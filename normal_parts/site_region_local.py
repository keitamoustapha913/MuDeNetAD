"""Refine broad material warnings with evidence from unusual local patches."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree

from .site_material_codes import patches


@dataclass
class PatchBank:
    mask: np.ndarray
    mean: np.ndarray
    transform: np.ndarray
    tree: cKDTree
    peak: float

    @classmethod
    def learn(cls, mask, training, validation):
        x = training[:, mask].reshape(-1, training.shape[-1])
        center = x.mean(0)
        values, vectors = np.linalg.eigh(np.cov(x.T))
        transform = vectors / np.sqrt(values.clip(0) + max(values.max() * 1e-4, 1e-12))
        bank = cls(mask, center, transform, cKDTree((x - center) @ transform), 0.0)
        bank.peak = float(bank.distance(validation[:, mask]).max())
        return bank

    def distance(self, x):
        return self.tree.query((x - self.mean) @ self.transform, k=1, eps=0.15)[0]

    def refine(self, features, prior):
        distances = self.distance(features[self.mask])
        high = distances.max()
        if high <= self.peak * (1.15 if prior.any() else 1.5):
            return None
        support = (
            cv.resize(
                self.mask.astype("B"), prior.shape[::-1], interpolation=cv.INTER_NEAREST
            )
            > 0
        )
        if prior.any() and (
            (prior & support).sum() < 0.8 * support.sum()
            or prior.sum() > 1.1 * support.sum()
        ):
            return None
        cut = max(self.peak * 0.33, high * 0.15)
        if (distances > cut).mean() > 0.25:
            return None
        grid = np.zeros(self.mask.shape, "f")
        grid[self.mask] = distances
        local = cv.resize(grid, prior.shape[::-1]) > cut
        return support, local


@dataclass
class LocalPatches:
    banks: list[PatchBank]

    @classmethod
    def learn(cls, parts, train, validation):
        t = np.stack([patches(im)[:, :, :6] for im in train[::5]])
        v = np.stack([patches(im)[:, :, :6] for im in validation])
        return cls([PatchBank.learn(m, t, v) for m, _ in parts])

    def predict(self, image, prior):
        features = patches(image)[:, :, :6]
        result = prior
        for bank in self.banks:
            change = bank.refine(features, prior)
            if change is not None:
                support, local = change
                result = (result & ~support) | local
        return result
