"""Learn corresponding attachment positions from continuous color profiles."""

import cv2 as cv
import numpy as np
import torch

from .island_appearance import discover
from .linked import band, basis, chroma, supports
from .position import PathNet, PositionNet


def scans(im, b, width):
    rows = []
    for j, box in enumerate(b):
        u, v = basis(box)
        a = np.arange(round(width * 0.5), round(width))
        t = np.arange(-round(width), round(width) + 1)
        grid = box[:2] + (1 - 2 * j) * a[None, :, None] * u + t[:, None, None] * v
        patch = cv.remap(im, grid.astype("f"), None, cv.INTER_LINEAR)
        q = chroma(patch).astype("f")
        win = round(width / 8)
        rows.append(
            np.stack(
                [
                    q[:, i : i + win].mean(1)
                    for i in range(0, len(a) - win + 1, max(1, win // 2))
                ]
            )
        )
    return np.stack(rows)


def offset(q, width):
    # Smooth along each profile only. Use relative strength around its peak
    # so a faint component can still supply an attachment coordinate.
    w = q.shape[-1] // 2
    smooth = cv.blur(q.reshape(-1, q.shape[-1]), (max(1, round(width / 16)), 1))
    p = smooth.argmax(-1).reshape(q.shape[:-1]) - w
    x = np.arange(q.shape[-1]) - w
    weights = np.where(abs(x - p[..., None]) <= round(width / 11), q**2, 0)
    return (weights @ x) / weights.sum(-1).clip(1)


def wire(im, b, width):
    l, r = np.rint(b[:, 0] + np.array([0.5, -0.5]) * width).astype(int)
    if not 0 <= l < r <= im.shape[1]:
        return None
    z = chroma(im[:, l:r])
    threshold = cv.threshold(z, 0, 255, cv.THRESH_OTSU)[0]
    mask, _ = band(im, (l, r), threshold)
    return mask, np.median(mask.sum(0)), (int(l), int(r))


class Attachment:
    @classmethod
    @torch.random.fork_rng(devices=[])
    def learn(cls, train, valid, seed):
        if not len(train) or not len(valid):
            return None
        layout = discover(train)
        if layout is None or layout[2] != 2:
            return None
        delta = np.median(
            [
                abs(np.diff(supports(im, *layout[:2])[:, :2], axis=0)[0])
                for im in train[:: max(1, len(train) // 24)]
            ],
            0,
        )
        self = cls()
        self.layout = layout
        self.turn = int(delta.argmax())
        images = [np.rot90(im, self.turn) for group in (train, valid) for im in group]
        boxes = [supports(im, *layout[:2]) for im in images]
        if any(len(b) != 2 for b in boxes):
            return None
        n = len(train)
        boxes = np.stack(boxes)
        width = self.width = float(np.median(boxes[:n, :, 2]))
        if width < 16 or np.min(boxes[:, 1, 0] - boxes[:, 0, 0]) < 1.5 * width:
            return None
        samples = [wire(im, b, width) for im, b in zip(images, boxes, strict=True)]
        if any(s is None for s in samples):
            return None
        masks, thickness, _ = zip(*samples, strict=True)
        self.thick = float(np.median(thickness[:n]))
        self.upper = max(thickness)
        if self.thick < 2:
            return None
        q = np.stack([scans(im, b, width) for im, b in zip(images, boxes, strict=True)])
        positions = offset(q, width)
        net = self.net = PositionNet.learn(positions[:n], seed)
        if net.model is None:
            return None
        p = positions[:, :, net.index]
        net.calibrate(p[n:])
        self.distance = abs(p[:, 0] - p[:, 1]).max()
        self.extreme = (abs(p) / boxes[:, :, 3]).max()
        self.floor = q[:, :, net.index].max(-1).min()
        self.paths = PathNet.learn(boxes[:n], p[:n], masks[:n], width, seed)
        return self if self.paths is not None else None

    def options(self, image):
        im = np.rot90(image, self.turn)
        b = supports(im, *self.layout[:2])
        if len(b) != 2:
            return
        sample = wire(im, b, self.width)
        if sample is None:
            return
        m, amount, (l, r) = sample
        out = np.zeros(im.shape[:2], "f")
        if amount > self.upper:
            out[:, l:r] = m
            yield "extra", np.rot90(out > 0, -self.turn)
            return
        q = scans(im, b, self.width)[:, self.net.index]
        p = offset(q, self.width)
        if q.max(-1).min() < self.floor or (abs(p) / b[:, 3]).max() > self.extreme:
            return
        neural = self.net.score(p) > self.net.limit
        distance = abs(p[0] - p[1]) > self.distance
        if not (neural or distance):
            return
        self.paths.localize(out, (l, r), b, p, self.thick)
        mask = np.rot90(out > 0, -self.turn)
        if neural:
            yield "pair", mask
        if distance:
            yield "distance", mask


def choose(area, options, method="pair"):
    if area:
        return None
    if "extra" in options:
        return "extra"
    if method in options:
        return method
    return None


class AttachmentReview:
    def __init__(self, prior, model):
        self.prior, self.model = prior, model

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_amount import AmountReview

        return cls(
            AmountReview.learn(train, valid, seed), Attachment.learn(train, valid, seed)
        )

    def predict(self, image):
        prior = self.prior.predict(image)
        if prior.any() or self.model is None:
            return prior
        opts = dict(self.model.options(image))
        return opts.get(choose(0, opts), prior)
