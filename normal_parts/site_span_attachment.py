"""Check whether a traced span reaches a learned attachment site."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .bridge import ends, measure


@dataclass
class Attachment:
    boxes: list
    mask: np.ndarray
    color: np.ndarray
    points: np.ndarray
    expected: np.ndarray

    @property
    def distance(self):
        return abs(self.expected - self.points)

    @classmethod
    @torch.no_grad()
    def locate(cls, image, bridge):
        boxes = ends(image, bridge.cut, bridge.response)
        if len(boxes) != 2:
            return None
        row = measure(image, boxes, bridge.cut, bridge.response)
        if row is None or row[1] is None:
            return None
        mask, points, color = row
        group = int(
            bridge.net(torch.tensor(color, dtype=torch.float32) / 127.5 - 1).argmax()
        )
        heights = np.array([box[3] for box in boxes])
        tops = np.array([box[1] for box in boxes])
        sites = bridge.pairs[group] * heights + tops
        nearest = abs(sites - points).argmin(0)
        return cls(boxes, mask, color, points, sites[nearest, np.arange(2)])

    def outline(self, image, bridge):
        side = self.distance.argmax()
        x, _, w, _ = self.boxes[side]
        edge = x if side else x + w
        sign = -1 if side else 1
        length = min(round(2.5 * bridge.pitch), self.mask.shape[1] - 1)
        span = self.mask[:, ::-1] if side else self.mask
        rows = np.where(span[:, max(0, length - 3) : length + 4])[0]
        out = np.zeros(image.shape[:2], np.uint8)
        if not len(rows):
            return out > 0
        # Trace the expected approach and the empty contact inside the support.
        target = round(self.expected[side])
        width = bridge.width
        cv.line(
            out,
            (edge, target),
            (edge + sign * length, round(np.median(rows))),
            1,
            max(1, round(width)),
        )
        cv.line(
            out,
            (edge - sign * round(bridge.pitch), target),
            (edge - sign * w, target),
            1,
            max(1, round(0.7 * width)),
        )
        direction = self.color - self.color.mean()
        norm = direction @ direction
        if norm < 1:
            return out > 0
        # Follow the observed material back from the displaced endpoint.
        z = image.astype(np.float32)
        active = ((z @ direction) / norm > 0.4) & (
            np.linalg.norm(z - self.color, axis=2) < 120
        )
        yy, xx = np.ogrid[: active.shape[0], : active.shape[1]]
        along = (xx - edge) * sign
        across = abs(yy - self.points[side])
        active &= (along >= -bridge.depth) & (along <= length) & (across < bridge.pitch)
        _, labels = cv.connectedComponents(active.astype(np.uint8))
        near = labels[(abs(along) < width) & (across < width)]
        if (near > 0).any():
            out[labels == np.bincount(near[near > 0]).argmax()] = 1
        return out > 0
