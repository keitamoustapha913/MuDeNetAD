"""Distinguish a second familiar component from a solid foreign object."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .site_stable_mass import bins


def components(mask):
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask.astype("B"))
    for i in np.argsort(-stats[1:, 4]) + 1:
        x, y, w, h, area = stats[i]
        region = np.s_[y : y + h, x : x + w]
        yield area, region, labels[region] == i


def examples(images, mass, area):
    for image in images:
        active = mass.weights[bins(image)] >= mass.threshold
        for j, (size, _, mask) in enumerate(components(active)):
            if j >= len(mass.typical):
                break
            if 0.5 * area < size < 1.5 * area:
                yield mask


def aligned(mask, fill=False):
    """Align the long edge and optionally fill indentations for self-supervision."""
    a = mask.astype("B")
    points = cv.findNonZero(a)
    if fill:
        cv.fillConvexPoly(a, cv.convexHull(points), 1)
    (x, y), (w, h), angle = cv.minAreaRect(points)
    if w < h:
        w, h, angle = h, w, angle + 90
    mat = cv.getRotationMatrix2D((x, y), angle, 1.0)
    mat[:, 2] += np.array([w / 2, h / 2]) - [x, y]
    crop = cv.warpAffine(a.astype("f"), mat, (round(w) + 1, round(h) + 1))
    return cv.resize(crop, (24, 24), interpolation=cv.INTER_AREA)


def fit(samples, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1),
            nn.SiLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(16, 1),
        )
        data = torch.from_numpy(
            np.stack([aligned(m, fill) for fill in (False, True) for m in samples])
        )[:, None]
        targets = torch.arange(len(data)).ge(len(samples)).float()
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(250):
            j = torch.randint(len(data), (64,))
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(data[j]).flatten(), targets[j]
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        return net.eval()


def rotations(fragment):
    y, x = np.where(fragment.template)
    side = round(np.hypot(np.ptp(x), np.ptp(y)) * fragment.scale) + 4
    center = (float(x.mean()), float(y.mean()))
    for angle in range(0, 360, 5):
        mat = cv.getRotationMatrix2D(center, angle, fragment.scale)
        mat[:, 2] += side // 2 - np.array(center)
        yield cv.warpAffine(fragment.template.astype("f"), mat, (side, side))


def subtract(mask, bank):
    """Find one normal part even when the two silhouettes touch."""
    y, x = np.where(mask)
    region = np.s_[y.min() : y.max() + 1, x.min() : x.max() + 1]
    side = len(bank[0])
    field = np.pad(mask[region].astype("f"), side)
    best = -np.inf
    for template in bank:
        response = cv.matchTemplate(field, template, cv.TM_CCORR_NORMED)
        _, score, _, (left, top) = cv.minMaxLoc(response)
        if score > best:
            best = score
            target = np.s_[top : top + side, left : left + side]
            matched = template
    field[target][matched > 0.5] = 0
    out = np.zeros_like(mask)
    out[region] = field[side:-side, side:-side]
    return out


@dataclass
class ExtraShape:
    area: float
    bank: list
    net: nn.Module
    limit: float
    fringe: bool = False

    @classmethod
    def learn(cls, fragment, mass, train, validation, seed):
        area = fragment.template.sum() * fragment.scale**2
        samples = list(examples(train[::8], mass, area))
        held = [aligned(m) for m in examples(validation, mass, area)]
        if not samples or not held:
            return None
        net = fit(samples, seed)
        with torch.no_grad():
            limit = float(net(torch.from_numpy(np.stack(held))[:, None]).max())
        return cls(area, list(rotations(fragment)), net, max(0.0, limit))

    @torch.no_grad()
    def predict(self, mass, image, prior):
        if not 1.5 * self.area < prior.sum() < 2.5 * self.area:
            return prior
        if not np.array_equal(prior, mass.predict(image)):
            return prior
        remaining = subtract(prior, self.bank)
        largest = next(components(remaining), None)
        if largest is None or largest[0] <= self.area / 2:
            return prior
        _, region, mask = largest
        if self.net(torch.from_numpy(aligned(mask))[None, None]).item() <= self.limit:
            return prior
        out = np.zeros_like(prior, dtype="B")
        out[region] = mask
        outline = cv.dilate(
            out, cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
        ).astype(bool)
        if self.fringe:
            return color_fringe(image, out.astype(bool), prior & ~remaining, outline)
        return outline


def color_fringe(image, core, matched, outline):
    """Include a faint connected continuation without growing through a matched part."""
    x = image.astype("f")
    color = x - x.mean(-1, keepdims=True)
    direction = np.median(color[core], axis=0)
    strength = (color @ direction) / max(direction @ direction, 1)
    allowed = core | ((strength > 0.2) & ~matched)
    labels = cv.connectedComponents(allowed.astype("B"))[1]
    extension = (labels == labels[core][0]) & ~outline
    # Ignore ordinary edge uncertainty and reject runaway background growth.
    if (outline & ~core).sum() < extension.sum() < core.sum():
        return outline | extension
    return outline
