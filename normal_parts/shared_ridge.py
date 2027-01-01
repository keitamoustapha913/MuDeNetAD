"""Measure fine extensions at native resolution on both ends of a repeated body."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from . import shared_bleed as previous
from . import shared_ends as ends


def views(image, model):
    for score, mats, crops in ends.align(image, model.parts, model.poses):
        if score <= 0.9:
            continue
        size = 2 * len(crops[0])
        pair = []
        for mat, crop in zip(mats, crops, strict=True):
            full = mat.copy()
            full[:, :2] /= 2
            patch = cv.warpAffine(
                image, full, (size, size), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
            )
            pair.append((mat, crop, full, patch))
        yield pair


def color_model(bank):
    mid = 2 * (bank.shape[1] // 4)
    stop = bank.shape[1] - 13
    center = bank[:, mid - 1 : mid + 2, 2:stop].reshape(-1, 3).astype(float)
    sides = mid + np.array([-11, -10, -9, 9, 10, 11])
    background = bank[:, sides, 2:stop].reshape(-1, 3).astype(float)
    delta = center.mean(0) - background.mean(0)
    weights = np.linalg.solve(
        np.cov(center.T) + np.cov(background.T) + np.eye(3), delta
    )
    scale = delta @ weights
    if scale < 1e-6:
        return None
    weights /= scale
    return weights, background.mean(0) @ weights


def support(foreground):
    mid = 2 * (foreground.shape[-1] // 4)
    a = np.arange(foreground.shape[-1] - 13)
    offsets = np.arange(-4, 5)
    y = mid + offsets[:, None, None] + offsets[None, :, None] * a / a[-1]
    return foreground[..., np.rint(y).astype(int), a + 1].mean(-1).max((-2, -1))


def outline(foreground):
    y, x = np.indices(foreground.shape)
    y -= 2 * (len(foreground) // 4)
    length = len(foreground) - 10
    fg = foreground & (abs(y) <= 0.8 * x + 4) & (x * x + y * y <= (length + 1) ** 2)
    _, labels = cv.connectedComponents(fg.astype("B"))
    connected = fg & np.isin(labels, np.unique(labels[(x < 5) & (abs(y) <= 4) & fg]))
    straight = (x <= length) & (abs(y) <= 2)
    if (connected & (abs(y) > 4)).sum() >= 6:
        return connected | straight, True
    end = np.where(connected & (abs(y) <= 3))[1].max(initial=0)
    return straight & (x >= end - 1), False


@dataclass
class Ridge:
    model: ends.Ends
    weights: np.ndarray
    offset: float
    limit: float

    @classmethod
    def learn(cls, model, images, valid):
        if model is None or not len(images) or not len(valid):
            return None
        train = [[v[3] for v in pair] for im in images for pair in views(im, model)]
        if not train or len(train[0][0]) < 26:
            return None
        color = color_model(np.stack([pair[model.side] for pair in train]))
        if color is None:
            return None
        calibration = [
            [v[3] for v in pair] for im in valid for pair in views(im, model)
        ]
        if not calibration:
            return None
        weights, offset = color
        bank = train + calibration
        minimum = min(
            support(np.asarray(bank[j : j + 128]) @ weights - offset > 0.3).max(1).min()
            for j in range(0, len(bank), 128)
        )
        return cls(model, weights, offset, 0.9 * minimum)

    @torch.no_grad()
    def options(self, image, prior):
        result = dict.fromkeys(("prior", "decoder", "shape", "complete"), prior)
        typical = self.model.parts.typical
        if prior.sum() >= 0.5 * typical:
            return result
        pairs = list(views(image, self.model))
        if not pairs:
            return result
        fg = (
            np.array([[v[3] for v in pair] for pair in pairs]) @ self.weights
            - self.offset
            > 0.3
        )
        scores = support(fg)
        j = scores.max(1).argmin()
        w = scores[j].argmax()
        if scores[j, w] >= self.limit:
            return result
        mat, crop, full, _ = pairs[j][w]
        inputs = torch.from_numpy(ends.ext.features(crop[None]))
        prob = (
            self.model.decoder(inputs)[:, 3:].sigmoid().reshape(crop.shape[:2]).numpy()
        )
        neural = cv.warpAffine(prob, mat, prior.shape[::-1]) > 0.5
        if prior.sum() >= 0.1 * typical and not np.array_equal(prior, neural):
            return result
        proposal, bent = outline(fg[j, w])
        shape = cv.warpAffine(proposal.astype("f"), full, prior.shape[::-1]) > 0.4
        result["decoder"] = neural
        result["shape"] = shape
        merged = shape & neural if bent else shape
        if merged.any():
            result["complete"] = merged
        return result


@dataclass
class Inspector:
    base: previous.Inspector
    ridge: Ridge | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        current = base
        while current is not None and not isinstance(current, ends.Inspector):
            current = getattr(current, "base", None)
        return cls(base, Ridge.learn(current.ends, images, valid) if current else None)

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.ridge is None
            else self.ridge.options(image, prior)["complete"]
        )
