"""Identify local texture that resembles a different discovered material."""

from dataclasses import dataclass
from itertools import chain

import cv2 as cv
import numpy as np
import torch
from torch import nn


def texture(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")
    return (gray - cv.GaussianBlur(gray, (9, 9), 2)) / 20


def centers(mask, shape):
    # The patch grid in site_material_codes has a stride of eight pixels.
    points = np.argwhere(cv.erode(mask.astype("B"), np.ones((3, 3), "B"))) * 8
    return points[((points >= 8) & (points + 16 <= shape)).all(axis=1)]


def fit(train, points, seed, steps=300):
    """Predict the region of origin from high-frequency content alone."""
    rng = np.random.default_rng(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(8, 12, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(12, len(points), 3, stride=2, padding=1),
            nn.AvgPool2d(4, stride=2, padding=1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(steps):
            tags = rng.integers(len(points), size=96)
            samples = []
            for tag in tags:
                y, x = points[tag][rng.integers(len(points[tag]))]
                samples.append(
                    train[rng.integers(len(train))][y - 8 : y + 16, x - 8 : x + 16]
                )
            batch = torch.from_numpy(np.stack(samples))[:, None]
            loss = nn.functional.cross_entropy(
                net(batch)[:, :, 1, 1], torch.from_numpy(tags)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@torch.no_grad()
def departures(net, residual, shape, count):
    if net is None:
        energy = cv.resize(abs(residual), shape[::-1], interpolation=cv.INTER_AREA)
        return [cv.blur(energy, (3, 3))] * count
    logits = net(torch.from_numpy(residual)[None, None])[0].numpy()
    best = logits.max(0)
    scores = []
    for layer in logits:
        field = cv.blur(best - layer, (3, 3))
        if field.shape != shape:
            field = cv.resize(field, shape[::-1])
        scores.append(field)
    return scores


def localize(field, mask, limit):
    high = mask & (field > limit)
    if not high.any():
        return np.zeros_like(mask)
    _, labels = cv.connectedComponents(((field > limit * 0.5) & mask).astype("B"))
    return np.isin(labels, np.unique(labels[high]))


@dataclass
class Origin:
    net: nn.Module | None
    masks: list[np.ndarray]
    limits: np.ndarray

    @classmethod
    def learn(cls, parts, train, validation, seed, mode="learned"):
        masks = [m for m, _ in parts]
        points = [centers(m, train.shape[1:3]) for m in masks]
        if len(points) < 2 or any(not len(p) for p in points):
            return None
        textures = [texture(im) for im in train]
        net = fit(textures, points, seed) if mode == "learned" else None
        limits = np.zeros(len(masks))
        for residual in chain(textures, map(texture, validation)):
            scores = departures(net, residual, masks[0].shape, len(masks))
            peaks = [field[m].max() for field, m in zip(scores, masks, strict=True)]
            limits = np.maximum(limits, peaks)
        return cls(net, masks, limits)

    def predict(self, image, prior):
        if prior.any():
            return prior
        fields = departures(
            self.net, texture(image), self.masks[0].shape, len(self.masks)
        )
        out = np.zeros_like(self.masks[0])
        for field, m, limit in zip(fields, self.masks, self.limits, strict=True):
            out |= localize(field, m, limit)
        return (
            cv.resize(
                out.astype("B"), prior.shape[::-1], interpolation=cv.INTER_NEAREST
            )
            > 0
        )
