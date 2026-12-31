"""Align quarter turns using an appearance reference from healthy photographs."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np


def thumbnail(image):
    return cv.resize(image, (32, 32), interpolation=cv.INTER_AREA)


def rotate(image, turns):
    return np.ascontiguousarray(np.rot90(image, turns)) if turns else image


def key(view):
    """Choose one direction consistently without specifying product coordinates."""
    return int(view[:, :16].sum()), view.tobytes()


@dataclass
class MarkFrame:
    reference: np.ndarray
    shape: tuple[int, int]
    turns: int

    @classmethod
    def fit(cls, images):
        h, w = images.shape[1:3]
        options = range(4) if h == w else (int(h > w), int(h > w) + 2)
        sums = {
            k: np.stack([thumbnail(rotate(im, k)) for im in images]).sum(axis=0)
            for k in options
        }
        turns = max(options, key=lambda k: key(sums[k]))
        reference = sums[turns].astype("f") / len(images)
        return cls(reference, (min(h, w), max(h, w)), turns)

    def training(self, images):
        return np.ascontiguousarray(np.rot90(images, self.turns, axes=(1, 2)))

    def align(self, image):
        h, w = image.shape[:2]
        if (min(h, w), max(h, w)) != self.shape:
            raise ValueError("Surface image dimensions differ from training")
        options = range(4) if h == w else (int(h > w), int(h > w) + 2)

        def distance(k):
            view = thumbnail(rotate(image, k))
            return float(np.mean((view - self.reference) ** 2)), view.tobytes()

        turns = min(options, key=distance)
        return rotate(image, turns), turns
