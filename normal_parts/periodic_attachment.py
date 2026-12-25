"""Complete low-contrast periodic parts using oriented views of normal attachments."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .mobile_texture import features
from .paired_extent import adjust, aligned, lengths
from .periodic_response import response


def views(gray, p, q, radius):
    """Sample both ends, with the positive horizontal axis pointing inward."""
    y, x = np.mgrid[-40:41:2, -44:45:2]
    axis = (q - p) / np.linalg.norm(q - p)
    offset = (axis * x[:, :, None] + axis[::-1] * [1, -1] * y[:, :, None]) * radius / 20
    return np.stack(
        [
            cv.remap(gray, grid.astype("f"), None, cv.INTER_LINEAR)
            for grid in (p + offset, q - offset)
        ]
    )


def canonical(gray, p, q, radius):
    """Normalize the segment length while preserving the scale beyond its ends."""
    length = np.linalg.norm(q - p)
    u = (q - p) / length
    y, x = np.mgrid[-40:41, -45:116]
    scale = radius / 20
    z = np.where(
        x < 0,
        x * scale,
        np.where(x > 100, (x - 100) * scale + length, x * length / 100),
    )
    grid = p + z[:, :, None] * u + y[:, :, None] * u[::-1] * [1, -1] * scale
    return cv.remap(gray, grid.astype("f"), None, cv.INTER_LINEAR)


def examples(images, inventory, extent, offset):
    radius = inventory.radius
    for image in images:
        anchors = inventory.model.locate(image)[0][:2, :2]
        crops, grid = aligned(image, anchors, radius)
        ends = lengths(extent.net, crops[None])[0]
        grid = adjust(crops, grid, ends)
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        for pose, end in zip(grid, ends):
            if (
                end >= pose.shape[1]
                or min(abs(extent.expected - end)) > extent.tolerance
            ):
                continue
            p, q = pose[24, 5], pose[24, end]
            p = p + (q - p) * offset / np.linalg.norm(q - p)
            if np.linalg.norm(q - p) > radius:
                yield views(gray, p, q, radius), canonical(gray, p, q, radius)


def normalize(x):
    low = F.avg_pool2d(x, 9, 1, 4, count_include_pad=False)
    detail = x - low
    return detail / (detail.square().mean((2, 3), keepdim=True) + 0.0001).sqrt()


def train(data, seed, steps=400, *, invert=False):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(1, 12, 5, 2),
        nn.SiLU(),
        nn.Conv2d(12, 20, 3, 2),
        nn.SiLU(),
        nn.Conv2d(20, 24, 3, 2),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear(24 * 4 * 4, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    a = torch.from_numpy(data).float() / 128 - 1
    for i in range(steps):
        idx = torch.randint(len(a), (32,))
        inp = a[idx].reshape(-1, 1, *a.shape[-2:])
        if i % 2:
            inp = inp.flip(2)
        inp = torch.roll(inp, tuple(torch.randint(-3, 4, (2,)).tolist()), (2, 3))
        # Blend both ends at the same opacity against smooth normal backgrounds.
        mix = torch.rand(32, 1, 1, 1).repeat_interleave(2, 0) * 0.95 + 0.05
        if invert:
            # Both ends belong to one object. Keep their contrast sign shared
            # while leaving each unrelated background unchanged.
            signs = torch.where(torch.rand(32, 1, 1, 1) < 0.5, -1.0, 1.0)
            mix *= signs.repeat_interleave(2, 0)
        bg = F.avg_pool2d(inp[torch.randperm(len(inp))], 7, 1, 3)
        score = net(normalize(inp * mix + bg * (1 - mix.abs()))).view(-1, 2)
        loss = F.cross_entropy(score, torch.zeros(len(idx), dtype=torch.long))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def scores(net, data):
    x = normalize(torch.from_numpy(data).float().reshape(-1, 1, 41, 45) / 128 - 1)
    return ((net(x) + net(x.flip(2))) / 2).numpy().reshape(-1, 2)


def project(shape, p, q, template, radius):
    scale = radius / 20
    length = np.linalg.norm(q - p)
    u = (q - p) / length
    y, x = np.mgrid[: shape[0], : shape[1]]
    g = np.stack([x, y], 2) - p
    a = g @ u
    gx = (
        np.where(
            a < 0,
            a / scale,
            np.where(a > length, 100 + (a - length) / scale, a * 100 / length),
        )
        + 45
    )
    gy = g @ (u[::-1] * [1, -1]) / scale + 40
    mask = cv.remap(template, gx.astype("f"), gy.astype("f"), cv.INTER_NEAREST)
    # Allow one cell of landmark localization uncertainty.
    size = 2 * round(max(shape) / 96) + 1
    return cv.dilate(mask, cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size))) > 0


@dataclass
class PeriodicAttachment:
    box: tuple
    ceiling: float
    limit: float
    radius: float
    net: nn.Module
    template: np.ndarray
    agreement: float

    @classmethod
    def learn(
        cls, images, validation, inventory, extent, terminal, box, seed, *, invert=False
    ):
        x, y, w, h = box
        if min(w, h) <= 64:
            return None
        radius = inventory.radius
        # Undo the footprint margin to start at the edge of the landmark.
        offset = terminal.size[0] * radius * 3 / 8
        pairs = list(examples(images, inventory, extent, offset))
        held = list(examples(validation, inventory, extent, offset))
        if len(pairs) < 32 or len(held) < 16:
            return None
        net = train(np.stack([v for v, _ in pairs]), seed, invert=invert)
        s = scores(net, np.stack([v for v, _ in held]))
        agreement = float((s[:, 0] > s[:, 1]).mean())
        if agreement < 0.9:
            return None
        median = np.median([v for _, v in held], 0).astype("uint8")
        _, template = cv.threshold(median, 0, 1, cv.THRESH_OTSU)
        if not template.any() or template.all():
            return None
        levels = [
            cv.cvtColor(im, cv.COLOR_BGR2GRAY)[y : y + h : 4, x : x + w : 4].copy()
            for im in images
        ]
        ceiling = float(np.percentile(levels, 98))
        limit = max(
            response(im, box, ceiling)[0]
            for split in (images, validation)
            for im in split
        )
        return cls(box, ceiling, limit, radius, net, template, agreement)

    def predict(self, image, texture):
        score, mask = response(image, self.box, self.ceiling)
        if score <= self.limit or mask is None:
            return None
        raw = texture.raw(features(image)[0])
        support = cv.resize(raw, image.shape[1::-1]) > 0
        if (mask & support).sum() < mask.sum() * 0.1:
            return None
        center, (w, h), angle = cv.minAreaRect(cv.findNonZero(np.uint8(mask)))
        if max(w, h) <= self.radius:
            return None
        t = np.deg2rad(angle + (90 if h > w else 0))
        v = np.array([np.cos(t), np.sin(t)]) * max(w, h) / 2
        p, q = center - v, center + v
        pair = views(cv.cvtColor(image, cv.COLOR_BGR2GRAY), p, q, self.radius)
        batch = np.stack(
            [np.roll(pair, (j, k), axis=(1, 2)) for j in [-2, 0, 2] for k in [-2, 0, 2]]
        )
        left, right = scores(self.net, batch).mean(0)
        if left == right:
            return mask
        if left < right:
            p, q = q, p
        return project(mask.shape, p, q, self.template, self.radius)
