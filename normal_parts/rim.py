"""Model concentric color profiles around possible surface irregularities."""

import cv2 as cv
import numpy as np


def grid():
    y, x = np.mgrid[-39:40:3, -39:40:3]
    angle = np.arange(32) * np.pi / 16
    direction = np.stack([np.cos(angle), np.sin(angle)], 1)
    centers = np.stack([x.ravel(), y.ravel()], 1)
    offsets = np.arange(0, 24, 2)[:, None, None] * direction
    return centers, np.float32((centers[:, None, None] + offsets).reshape(-1, 32, 2))


CENTERS, GRID = grid()


def profiles(image, row):
    crop = cv.getRectSubPix(image, (128, 128), tuple(map(float, row[:2])))
    a = cv.remap(crop.astype("f"), GRID + 64, None, cv.INTER_LINEAR)

    def mean(z):
        return cv.reduce(z, 1, cv.REDUCE_AVG).reshape(len(CENTERS), 12, 3)

    avg = mean(a)
    return np.concatenate([avg, np.sqrt(np.maximum(mean(a * a) - avg * avg, 0))], 2)


def evidence(a):
    mu, s = a[:, :, :3], a[:, :, 3:]
    inner = (mu[:, 2:-4] + mu[:, 1:-5]) / 2
    outer = (mu[:, 5:-1] + mu[:, 6:]) / 2
    scale = np.sqrt((s[:, 5:-1] ** 2 + s[:, 6:] ** 2) / 2)
    contrast = (outer - inner).std(2)
    return np.stack([contrast, contrast / (6 + (scale + s[:, 2:-4]).mean(2) / 2)])


def segment(image, center, radius):
    x, y = map(int, center)
    dy, dx = np.ogrid[: image.shape[0], : image.shape[1]]
    dist = (dy - y) ** 2 + (dx - x) ** 2
    area = dist <= radius**2
    surrounding = (dist > radius**2) & (dist <= (radius + 5) ** 2)
    if not surrounding.any() or not (dist <= (radius / 3) ** 2).any():
        return area, area
    color = image.astype("f")
    direction = color[dist <= (radius / 3) ** 2].mean(0) - color[surrounding].mean(0)
    value = color @ direction
    if np.ptp(value[area]) == 0:
        return area, area
    raw = cv.normalize(value[area], None, 0, 255, cv.NORM_MINMAX, cv.CV_8U)
    _, selected = cv.threshold(raw, 0, 1, cv.THRESH_OTSU)
    binary = np.zeros(area.shape, "uint8")
    binary[area] = selected.ravel()
    _, labels = cv.connectedComponents(binary)
    ids = np.unique(labels[dist <= (radius / 3) ** 2])
    return area, np.isin(labels, ids[ids > 0])


class RimSurface:
    def __init__(self, inventory, limits):
        self.inventory = inventory
        self.limits = limits

    @classmethod
    def learn(cls, inventory, train, validation, seed):
        limits = {}
        for split, images in enumerate((train, validation)):
            group = {}
            for im in images:
                found = inventory.components(im)
                if found is None:
                    continue
                for row, kind in zip(*found, strict=True):
                    values = evidence(profiles(im, row)).max(1)
                    group[int(kind)] = np.maximum(group.get(int(kind), 0), values)
            if split == 0:
                limits = group
            else:
                limits = {
                    k: np.maximum(v, group[k]) for k, v in limits.items() if k in group
                }
        return cls(inventory, limits)

    def report(self):
        return {str(k): a.tolist() for k, a in self.limits.items()}

    def proposals(self, image):
        found = self.inventory.components(image)
        if found is None:
            return
        for row, kind in zip(*found, strict=True):
            if kind not in self.limits:
                continue
            scores = evidence(profiles(image, row)) / np.maximum(
                self.limits[kind][:, None], 1e-6
            )
            for name, field in (
                ("raw", scores[0]),
                ("relative", scores[1]),
                ("joint", scores.min(0)),
            ):
                if field.max() <= 1:
                    continue
                j, k = np.unravel_index(field.argmax(), field.shape)
                center = np.rint(row[:2] + CENTERS[j] + 0.5).astype(int)
                yield name, segment(image, center, 6 + 2 * k)

    def predict(self, image):
        result = np.zeros(image.shape[:2], bool)
        for label, (_, mask) in self.proposals(image):
            if label == "joint":
                result |= mask
        return result if result.any() else None
