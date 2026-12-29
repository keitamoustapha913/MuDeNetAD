"""Measure fine patch novelty against observed healthy examples at each location."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np


def patches(image, subdivisions=4):
    size = 16 * subdivisions
    small = cv.resize(image, (size, size), interpolation=cv.INTER_AREA)
    return (
        small.reshape(16, subdivisions, 16, subdivisions, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(256, -1)
        .astype("f")
    )


@dataclass
class Memory:
    mean: np.ndarray
    scale: np.ndarray
    bank: np.ndarray

    @classmethod
    def learn(cls, patches):
        mean = patches.mean(0)
        scale = patches.std(0).clip(4)
        return cls(mean, scale, ((patches - mean) / scale).transpose(1, 0, 2).copy())

    def distances(self, query):
        """Return nearest, fourth and typical distances without a pixelwise tensor."""
        q = ((query - self.mean) / self.scale).transpose(1, 0, 2).copy()
        b = self.bank
        d = q @ b.transpose(0, 2, 1)
        d *= -2
        d += (q * q).sum(2)[:, :, None]
        d += (b * b).sum(2)[:, None, :]
        d /= b.shape[2]
        np.maximum(d, 0, out=d)
        d.partition((0, 3, len(self.bank[0]) // 2), axis=-1)
        return np.sqrt(d[:, :, [0, 3, len(self.bank[0]) // 2]]).transpose(1, 0, 2)
