"""Learn component orientation from rotations of aligned healthy patches."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_placements as placements
from .shared_variants import register


def match(image, box, template, k=0):
    a, b, w, h = box
    mid = np.array([a + (w - 1) / 2, b + (h - 1) / 2])
    matrix = cv.getRotationMatrix2D(tuple(mid), 45 * k, 1)
    aligned = cv.warpAffine(image, matrix, image.shape[1::-1])
    cost = cv.matchTemplate(aligned, template, cv.TM_SQDIFF)
    left, top = max(0, a - 6), max(0, b - 7)
    value, _, (x, y), _ = cv.minMaxLoc(cost[top : b + 8, left : a + 7])
    x += left
    y += top
    center = cv.invertAffineTransform(matrix) @ np.r_[mid + [x - a, y - b], 1]
    return np.sqrt(max(0, value) / template.size), aligned[y : y + h, x : x + w], center


def rotate(t, k):
    h, w = t.shape[:2]
    c = ((w - 1) / 2, (h - 1) / 2)
    r = cv.warpAffine(t, cv.getRotationMatrix2D(c, -45 * k, 1), (w, h))
    y, x = np.indices((h, w))
    r[np.hypot(y - c[1], x - c[0]) > min(h, w) * 0.46] = 0
    return r


def periphery(t, p):
    h, w = t.shape[:2]
    y, x = np.indices((h, w))
    radius = np.hypot((x - (w - 1) / 2) / w, (y - (h - 1) / 2) / h)
    return np.linalg.norm(t - p, axis=2)[(radius > 0.25) & (radius < 0.45)].mean()


def train(bank, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Conv2d(3, 12, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(12, 24, 3),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(4),
            nn.Flatten(),
            nn.Linear(384, 8),
        )
        x = torch.tensor(
            np.stack([rotate(t, k) for t in bank for k in range(8)]).transpose(
                0, 3, 1, 2
            )
            / 255
        )
        opt = torch.optim.Adam(net.parameters(), lr=0.004)
        for _ in range(350):
            ids = torch.randint(len(x), (32,))
            loss = nn.functional.cross_entropy(net(x[ids]), ids % 8)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@dataclass
class Orientation:
    box: np.ndarray
    templates: list
    net: nn.Module
    limit: float
    boundary: float
    core: tuple

    @classmethod
    def learn(cls, parts, images, valid, seed):
        if parts is None:
            return None
        row, col = parts.model.crop
        cx, cy = (col.start + col.stop) / 2, (row.start + row.stop) / 2
        boxes = [
            box
            for box in parts.boxes
            for a, b, w, h in [box]
            if a <= cx < a + w and b <= cy < b + h and min(w, h) >= 10
        ]
        if len(boxes) != 1:
            return None
        box = boxes[0]
        a, b, w, h = box
        x = np.stack([register(im)[0] for im in images])
        labels = parts.model.labels
        templates = []
        for i in np.unique(labels):
            subset = x[labels == i]
            t = subset[:, b : b + h, a : a + w].mean(0)
            for _ in range(3):
                t = np.median([match(im, box, t)[1] for im in subset], axis=0)
            templates.append(t)
        bank = [match(im, box, templates[g])[1] for im, g in zip(x, labels)]
        net = train(bank, seed)
        errors = []
        edge = []
        for im in [*x, *(register(im)[0] for im in valid)]:
            candidates = [match(im, box, t) for t in templates]
            g = np.argmin([r[0] for r in candidates])
            d, p, _ = candidates[g]
            errors.append(d)
            edge.append(periphery(templates[g], p))
        return cls(
            box,
            templates,
            net,
            max(errors),
            max(edge),
            parts.model.examples.shape[1:3][::-1],
        )

    @torch.no_grad()
    def options(self, image, prior):
        result = dict.fromkeys(("prior", "template", "whole", "complete"), prior)
        x, shift = register(image)
        found = [[match(x, self.box, t, k) for t in self.templates] for k in range(8)]
        errors = np.array([[r[0] for r in row] for row in found])
        k, g = np.unravel_index(errors.argmin(), errors.shape)
        if k == 0 or errors[k, g] > self.limit or errors[k, g] >= 0.8 * errors[0].min():
            return result
        center = found[k][g][2]
        size = tuple(map(int, self.box[2:]))
        patch = cv.getRectSubPix(x, size, tuple(center))
        logits = self.net(torch.tensor(rotate(patch, 0).transpose(2, 0, 1)[None] / 255))

        def outline(dims):
            mask = np.zeros(x.shape[:2], "B")
            for angle in [0, 45 * int(k)]:
                corners = cv.boxPoints((tuple(center), tuple(map(int, dims)), angle))
                cv.fillConvexPoly(mask, np.rint(corners).astype("i"), 1)
            return (
                cv.resize(
                    np.roll(mask, -np.array(shift), axis=(0, 1)),
                    prior.shape[::-1],
                    interpolation=cv.INTER_NEAREST,
                )
                > 0
            )

        whole = outline(size)
        t = self.templates[g]
        result["template"] = (
            whole if periphery(t, rotate(t, k)) > self.boundary else outline(self.core)
        )
        if int(logits.argmax()) == k:
            result["whole"] = whole
            result["complete"] = result["template"]
        return result


@dataclass
class Inspector:
    base: placements.Inspector
    orientation: Orientation | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = placements.Inspector.learn(sources, images, valid, seed)
        return cls(base, Orientation.learn(base.placements, images, valid, seed))

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.orientation is None
            else self.orientation.options(image, prior)["complete"]
        )
