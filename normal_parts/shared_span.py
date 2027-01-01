"""Predict component dimensions, intervening appearance and relative attachment."""

import cv2 as cv
import numpy as np
import torch

from .context import ContextNet
from .island_appearance import discover
from .linked import band, chroma, rectangle, supports
from .position import PathNet, PositionNet, probes


def code(boxes, color):
    return np.vstack((np.repeat(boxes[:, 3:4], 3, 1), color))


class Span:
    def detect(self, image):
        return supports(image, *self.layout[:2])

    def observe(self, image, b):
        l, r = round(b[0, 0] + self.width / 2), round(b[1, 0] - self.width / 2)
        mask, color = band(image, (l, r), self.threshold)
        return (l, r), mask, code(b, color)

    @classmethod
    @torch.random.fork_rng(devices=[])
    def learn(cls, train, valid, seed):
        self = cls()
        self.layout = discover(train)
        if self.layout is None or self.layout[2] != 2:
            return None
        delta = np.median(
            [
                abs(np.diff(self.detect(im)[:, :2], axis=0)[0])
                for im in train[:: max(1, len(train) // 24)]
            ],
            0,
        )
        self.turn = int(delta.argmax())
        images = np.rot90(train, self.turn, axes=(1, 2))
        boxes = [self.detect(im) for im in images]
        if any(len(b) != 2 for b in boxes):
            return None
        boxes = np.stack(boxes)
        self.typical = np.median(boxes, 0)
        self.width = float(np.median(boxes[:, :, 2]))
        gaps = boxes[:, 1, 0] - boxes[:, 0, 0]
        if gaps.min() < self.width * 1.5:
            return None
        center = images.shape[2] // 2
        data = np.stack([chroma(im[:, center - 10 : center + 10]) for im in images])
        self.threshold = cv.threshold(data.reshape(-1, 1), 0, 255, cv.THRESH_OTSU)[0]
        observations = [
            self.observe(im, b) for im, b in zip(images, boxes, strict=True)
        ]
        masks = [row[1] for row in observations]
        widths = [m.sum() / m.shape[1] for m in masks]
        self.thick = float(np.median(widths))
        if self.thick < 2:
            return None
        self.min_gap = float(gaps.min())
        self.range = [min(widths), max(widths)]
        codes = np.stack([row[2] for row in observations])
        self.mu = codes.mean(0)
        self.std = codes.std(0).clip(1)
        x = (codes - self.mu) / self.std
        shuffled = x.copy()
        rng = np.random.default_rng(seed)
        for i in range(1, 3):
            shuffled[:, i] = rng.permutation(x[:, i])
        self.nets = {
            k: ContextNet.fit(v, seed)
            for k, v in (("normal", x), ("shuffle", shuffled))
        }
        pos = np.stack(
            [
                probes(im, b, self.width, self.threshold)
                for im, b in zip(images, boxes, strict=True)
            ]
        )
        self.position = PositionNet.learn(pos, seed)
        offsets = pos[:, :, self.position.index]
        self.paths = PathNet.learn(boxes, offsets, masks, self.width, seed)
        # Learn the range of plausible paths when no attachment location is visible.
        self.hidden = PathNet.learn(
            boxes, np.zeros_like(offsets), masks, self.width, seed
        )
        self.limits = dict.fromkeys(self.nets, 1.0)
        for im in np.rot90(valid, self.turn, axes=(1, 2)):
            b = self.detect(im)
            if len(b) != 2:
                return None
            self.min_gap = min(self.min_gap, float(b[1, 0] - b[0, 0]))
            _, m, c = self.observe(im, b)
            w = m.sum() / m.shape[1]
            self.range = [min(self.range[0], w), max(self.range[1], w)]
            for k, net in self.nets.items():
                self.limits[k] = max(
                    self.limits[k],
                    float(net.deviations(((c - self.mu) / self.std)[None]).max()),
                )
            self.position.calibrate([self.offsets(im, b)])
        return self

    def offsets(self, im, b):
        return probes(im, b, self.width, self.threshold, self.position.index)[:, 0]

    def predict(self, image, mode="hidden"):
        mask, event = self.infer(np.ascontiguousarray(np.rot90(image, self.turn)), mode)
        return np.rot90(mask, -self.turn) > 0, event

    def infer(self, im, mode):
        out = np.zeros(im.shape[:2], "f")
        b = self.detect(im)
        if not len(b):
            return out + 1, "empty"
        if len(b) == 1:
            i = np.argmax(abs(self.typical[:, 0] - b[0, 0]))
            missing = self.typical[i].copy()
            missing[2:4] = b[0, 2:4]
            rectangle(out, missing, 1)
            return out, "missing"
        if len(b) > 2:
            for box in b[1:-1]:
                rectangle(out, box, 1)
            return out, "extra"
        tolerance = self.thick if mode in ("margin", "hidden") else 0
        if b[1, 0] - b[0, 0] < self.min_gap - tolerance:
            return out + 1, "spacing"
        (l, r), mask, c = self.observe(im, b)
        w = mask.sum() / (r - l)
        offset = self.offsets(im, b)

        def path():
            if self.paths is not None:
                self.paths.localize(out, (l, r), b, np.nan_to_num(offset), self.thick)

        if w < self.range[0] / 2:
            if mode == "hidden" and self.hidden is not None:
                self.hidden.localize(out, (l, r), b, np.zeros(2), self.thick)
            else:
                path()
            return out, "absent"
        if w > self.range[1] * 1.25:
            out[:, l:r] = mask
            return out, "surplus"
        if mode in ("margin", "hidden"):
            mode = "normal"
        if (
            mode in self.nets
            and self.nets[mode].deviations(((c - self.mu) / self.std)[None]).max()
            > self.limits[mode]
        ):
            out[:, l:r] = mask
            for box in b:
                rectangle(out, box, 1)
            return out, "conflict"
        if mode != "spacing" and self.position.score(offset) > self.position.limit:
            path()
            return out, "offset"
        return out, "clear"
