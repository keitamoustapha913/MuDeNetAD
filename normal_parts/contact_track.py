"""Estimate local attachment displacement relative to a normal occupancy map."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .landmark_pair import bins


def frame(window, polygon):
    # Extrapolate from the learned local coordinate system into the adjacent span.
    u, v = np.meshgrid(np.linspace(0, 2, 221), np.linspace(-1.5, 1.5, 91))
    transform = cv.getAffineTransform(np.float32(window[:3]), np.float32(polygon[:3]))
    return cv.transform(np.float32(np.stack((u, v), axis=-1)), transform)


def projection(grid, mask, shape):
    h, w = grid.shape[:2]
    transform = cv.getAffineTransform(
        np.float32([[0, 0], [w - 1, 0], [0, h - 1]]),
        np.float32([grid[0, 0], grid[0, -1], grid[-1, 0]]),
    )
    return (
        cv.warpAffine(np.uint8(mask), transform, shape[::-1], flags=cv.INTER_NEAREST)
        > 0
    )


@dataclass
class ContactTrack:
    window: np.ndarray
    expected: np.ndarray
    thickness: int

    @classmethod
    def learn(cls, window, samples):
        if len(samples) < 16:
            return None
        probability = np.mean(samples, axis=0)
        expected = probability > 0.35
        start = expected.shape[1] // 2
        width = round(float(np.median(np.sum(expected[:, start : start + 10], axis=0))))
        if width < 1 or width > expected.shape[0] // 3:
            return None
        return cls(window, expected, width)

    def difference(self, colors):
        out = np.zeros_like(colors, "uint8")
        start = colors.shape[1] // 2
        outer = colors[:, start + self.thickness :]
        if not outer.any():
            return out
        code = np.bincount(outer.ravel())[1:].argmax() + 1
        _, labels = cv.connectedComponents(np.uint8(colors == code))
        component = (
            np.bincount(labels[:, start + self.thickness :].ravel())[1:].argmax() + 1
        )
        visible = labels == component
        first = np.flatnonzero(visible.any(0))[0]
        if first > start:
            # Bridge a separated tip to the normal mouth of the attachment.
            y = np.median(np.where(visible[:, first : first + self.thickness])[0])
            center = np.median(np.where(self.expected[:, start : start + 10])[0])
            cv.line(
                out,
                (start - self.thickness // 2, round(center)),
                (int(first), round(y)),
                1,
                self.thickness,
            )
        elif visible.sum(0).max() <= 2 * self.thickness:
            # Stop once the observed material rejoins the normal track. If the
            # support has the same color, their merged silhouette is ambiguous.
            end = start
            while (
                end < colors.shape[1]
                and not (visible[:, end] & self.expected[:, end]).any()
            ):
                end += 1
            out[:, :end] = visible[:, :end] & ~self.expected[:, :end]
            out[:, start:end] |= self.expected[:, start:end] & ~visible[:, start:end]
        return out

    def predict(self, image, palette, polygon):
        grid = frame(self.window, polygon)
        colors = cv.remap(np.uint8(palette[bins(image)]), grid, None, cv.INTER_NEAREST)
        return projection(grid, self.difference(colors), image.shape[:2])
