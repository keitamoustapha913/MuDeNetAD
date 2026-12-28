"""Recheck low-contrast connections using the healthy endpoint correspondence."""

from dataclasses import dataclass

import numpy as np

from .bridge import box_at, ends, measure, polygon


def detached(shape, b, boxes, mask, points):
    top = np.array([v[1] for v in boxes])
    height = np.array([v[3] for v in boxes])
    relative = (points - top) / height
    outside = np.flatnonzero((relative < 0) | (relative > 1))
    if len(outside) != 1:
        return None
    j = int(outside[0])
    sizes = np.abs(height[:, None] - b.heights).argmin(1)
    if sizes[0] != sizes[1]:
        return None
    pairs = b.pairs[sizes[j]]
    partner = 1 - j
    slot = np.argmin(abs(pairs[:, partner] - relative[partner]))
    expected = top[j] + height[j] * pairs[slot, j]
    edge = boxes[1][0] if j else boxes[0][0] + boxes[0][2]
    direction = 1 - 2 * j
    body = mask[:, ::-1] if j else mask
    y, x = np.where(body)
    inside = (y >= top[j]) & (y < top[j] + height[j])
    if not inside.any():
        return None
    distance = min(b.depth, max(b.width, int(x[inside].min()) + b.width))
    junction = edge + direction * distance
    near = y[abs(x - distance) <= b.width]
    if not len(near):
        return None
    middle = np.median(near)
    out = np.zeros(shape, "B")
    polygon(out, edge, junction, expected, middle, b.width / 2)
    polygon(out, edge, junction, points[j], middle, b.width / 2)
    polygon(
        out, edge - direction * b.depth / 3, edge, points[j], points[j], b.width / 2
    )
    box_at(out, edge - direction * b.depth / 2, expected, b.pitch, b.width)
    return out > 0


@dataclass
class Attachment:
    bridge: object
    cut: float
    maximum: float
    names = ("attachment_contrast", "attachment_count", "attachment_location")

    @classmethod
    def learn(cls, visible, val):
        if visible is None or not len(val):
            return None
        b = visible.bridge
        data = [(image, b.orient(image), ends(b.orient(image), b.cut)) for image in val]
        if any(len(boxes) != 2 for _, _, boxes in data):
            return None
        for fraction in (1, 0.875, 0.75, 0.625, 0.5):
            cut = b.cut * fraction
            widths = []
            for image, im, boxes in data:
                row = measure(im, boxes, cut)
                if row is None or row[1] is None or b.options(image, span_cut=cut):
                    break
                widths.append(row[0].sum() / row[0].shape[1])
            if len(widths) == len(data):
                return cls(b, cut, max(widths))
        return None

    def options(self, image, prior):
        keep = [prior] * len(self.names)
        if prior.any():
            return keep
        b = self.bridge
        im = b.orient(image)
        found = ends(im, b.cut)
        if len(found) < 2:
            return keep
        boxes = [found[0], found[-1]]
        left = boxes[0][0] + boxes[0][2]
        right = boxes[1][0]
        if right - left < b.gap * 0.75:
            return keep
        mask, points, _ = measure(im, boxes, self.cut)
        if points is None:
            return keep
        if len(found) == 2:
            alarm = b.options(image, span_cut=self.cut)
            if alarm:
                return [next(iter(alarm.values()))] * len(self.names)
            local = detached(im.shape[:2], b, boxes, mask, points)
            if local is not None:
                keep[-1] = b.orient(local)
        elif mask.sum() / mask.shape[1] > 1.5 * self.maximum and all(
            x[3] < min(b.heights) * 0.5 for x in found[1:-1]
        ):
            out = np.zeros(im.shape[:2], bool)
            out[:, left:right] = mask
            keep[1:] = [b.orient(out)] * 2
        return keep
