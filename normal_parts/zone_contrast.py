"""Resolve the orientation of large fragments using contrast learned across zones."""

import cv2 as cv
import numpy as np

from .zone_completion import canonical, complete
from .zone_surface import views, windows


def separate(tile, reference, channels):
    """Keep the connected region with the most high-contrast material."""
    high, low, span = channels
    color = tile[:, :, high].astype("f") - tile[:, :, low]
    change = cv.subtract(tile, reference).max(2)
    strong = (color > span * 0.5) & (change > 100)
    visible = strong | ((color > span * 0.14) & (change > 37))
    count, labels = cv.connectedComponents(np.uint8(visible))
    index = np.bincount(labels[strong], minlength=count).argmax()
    part = visible & (labels == index)
    return np.stack([part & strong, part & ~strong], 2).astype("f")


class ZoneContrast:
    @classmethod
    def learn(cls, train, boxes):
        self = cls()
        self.regions = windows(boxes, train[0].shape[:2])
        tiles = np.stack(
            [views(im, self.regions) for im in train[:: max(1, len(train) // 62)]]
        )
        self.background = np.median(tiles, 0).astype("uint8")
        pixels = np.vstack(
            [
                im[cv.subtract(im, bg).max(2) > 160]
                for row in tiles
                for im, bg in zip(row, self.background, strict=True)
            ]
        )
        if not len(pixels):
            return None
        median = np.median(pixels, axis=0)
        if np.ptp(median) < 1:
            return None
        self.channels = (median.argmax(), median.argmin(), np.ptp(median))
        masks = [
            separate(im, bg, self.channels)
            for row in tiles
            for im, bg in zip(row, self.background, strict=True)
        ]
        self.mass = np.median([mask.sum() for mask in masks])
        if self.mass <= 0:
            return None
        aligned = [
            canonical(mask, 112)
            for mask in masks
            if abs(mask.sum() / self.mass - 1) < 0.07
        ]
        if len(aligned) < 16:
            return None
        template = np.mean(aligned, axis=0)
        self.template = template
        self.bank = []
        for angle in range(0, 360, 3):
            mat = cv.getRotationMatrix2D((56, 56), angle, 1)
            rotated = cv.warpAffine(template, mat, (112, 112))
            # The faint material covers less area but disambiguates the direction.
            self.bank.append((rotated * np.float32([1, 4]), rotated.sum(2)))
        return self

    def predict(self, image, index):
        x, y, n = self.regions[index]
        tile = cv.resize(image[y : y + n, x : x + n], (112, 112))
        observed = separate(tile, self.background[index], self.channels)
        # When most material is visible the silhouette model can locate a thin gap.
        if not 0.1 * self.mass < observed.sum() < 0.8 * self.mass:
            return None
        absent = complete(observed, self.bank, cutoff=0.28)
        result = np.zeros(image.shape[:2], bool)
        result[y : y + n, x : x + n] = cv.resize(absent.astype("f"), (n, n)) > 0.5
        return result if result.any() else None
