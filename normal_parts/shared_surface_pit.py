"""Recognize isolated color changes at several scales and outline synthetic pits."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .shared_experts import groups
from .shared_surface_shading import collect, parts_for

SIZES = (3, 5, 7, 9)
MODES = ("fine", "broad", "disk", "joint")


def locate(crop):
    """Find the strongest locally darker point on an 80-pixel inventory crop."""
    x = crop.astype("f")
    a = cv.blur(x, (3, 3))
    b = cv.blur(x, (17, 17))
    y, z = np.ogrid[-40:40, -40:40]
    score = (
        np.linalg.norm(a - b, axis=-1)
        * (a.mean(2) < b.mean(2))
        * (y * y + z * z < 27**2)
    )
    return (
        np.unravel_index(score.argmax(), score.shape) if score.max() > 0 else (40, 40)
    )


def patch_at(crop, point):
    j, i = point
    padded = cv.copyMakeBorder(crop, 16, 16, 16, 16, cv.BORDER_REFLECT)
    return padded[j : j + 33, i : i + 33]


def samples(patch):
    y, x = np.ogrid[-16:17, -16:17]
    radius = np.hypot(y, x)
    ring = patch[(radius >= 6) & (radius <= 12)]
    centers = np.stack([cv.blur(patch.astype("f"), (s, s))[16, 16] for s in SIZES])
    return ring.astype("f"), centers


def direction(rings):
    """Use the second principal direction, signed toward the typical surface."""
    colors = np.concatenate(rings)
    _, axes = np.linalg.eigh(np.cov(colors.T))
    axis = axes[:, 1]
    return -axis if colors.mean(0) @ axis < 0 else axis


def scores(row, axis):
    ring, centers = row
    baseline = np.percentile(ring @ axis, 10)
    noise = ring[:, axis.argmin()].std()
    return (baseline - centers @ axis) / (noise + 3)


@torch.random.fork_rng(devices=[])
def fit(crops, u, seed):
    torch.manual_seed(seed)
    x = torch.tensor(np.stack(crops), dtype=torch.float32).permute(0, 3, 1, 2)
    axis = torch.tensor(u, dtype=torch.float32).view(1, 3, 1, 1)
    net = nn.Sequential(
        nn.Conv2d(3, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, dilation=2, padding=2),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, dilation=4, padding=4),
        nn.SiLU(),
        nn.Conv2d(12, 8, 3, dilation=4, padding=4),
        nn.SiLU(),
        nn.Conv2d(8, 1, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    grid = torch.arange(-16, 17)
    coords = torch.stack(torch.meshgrid(grid, grid, indexing="ij"))
    for step in range(300):
        count = 12
        idx = torch.randint(len(x), (count, 1, 1))
        y, z = coords[:, None] + torch.randint(25, 56, (2, count, 1, 1))
        batch = x.permute(0, 2, 3, 1)[idx, y, z].permute(0, 3, 1, 2)
        offsets = coords - torch.randn(count, 2, 1, 1) * 2
        radius = 6 + torch.rand(count, 2, 1, 1) * 8
        dist = ((offsets / radius).square().sum(1, keepdim=True)).sqrt()
        noise = F.interpolate(
            torch.randn(count, 1, 7, 7), size=(33, 33), mode="bilinear"
        )
        target = (dist + 0.13 * noise < 1).float()
        alpha = F.avg_pool2d(target, 5, 1, 2)
        core = torch.exp(
            -((coords - torch.randn(count, 2, 1, 1)) ** 2).sum(1, keepdim=True) / 15
        )
        mask = (0.25 + 0.75 * core + 0.1 * noise) * alpha
        shadow = (batch * 0.25 + axis * 20 + torch.randn(count, 3, 1, 1) * 4) * mask
        edit = batch - shadow
        out = net(inputs(edit, axis))
        loss = F.binary_cross_entropy_with_logits(out, target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


def inputs(x, axis):
    v = (x * axis).sum(1, keepdim=True)
    a = x.mean(1, keepdim=True)
    return torch.cat(
        [(z - z.mean((2, 3), keepdim=True)) / 20 for z in [a, v]]
        + [(v - F.avg_pool2d(v, 7, 1, 3, count_include_pad=False)) / 10],
        1,
    )


def run(net, patch, u):
    x = torch.tensor(patch[None], dtype=torch.float32).permute(0, 3, 1, 2)
    with torch.no_grad():
        p = inputs(x, torch.tensor(u, dtype=torch.float32).view(1, 3, 1, 1))
        return (
            torch.stack([net(p.rot90(k, (2, 3))).rot90(-k, (2, 3)) for k in range(4)])
            .mean(0)[0, 0]
            .numpy()
        )


def project(mask, point, side):
    j, i = point
    grid = np.zeros((112, 112), "B")
    grid[j : j + 33, i : i + 33] = mask
    return cv.resize(grid[16:-16, 16:-16], (side, side)) > 0


@dataclass
class Surface:
    axis: np.ndarray
    limits: np.ndarray
    net: nn.Module

    @classmethod
    def learn(cls, crops, valid, seed):
        rows = [samples(patch_at(c, locate(c))) for c in crops + valid]
        axis = direction([row[0] for row in rows[: len(crops)]])
        limits = np.max([scores(row, axis) for row in rows], 0)
        if not np.all(limits > 0):
            return None
        return cls(axis, limits, fit(crops, axis, seed).eval())

    def masks(self, crop, side):
        point = locate(crop)
        patch = patch_at(crop, point)
        accepted = scores(samples(patch), self.axis) > self.limits
        if not (accepted[0] or accepted[-1]):
            return {}
        result = {}
        learned = project(run(self.net, patch, self.axis) > 0, point, side)
        if accepted[0]:
            result["fine"] = learned
        if accepted[-1]:
            result["broad"] = learned
        if accepted.all():
            y, x = np.ogrid[-16:17, -16:17]
            result["disk"] = project(y * y + x * x < 12**2, point, side)
            result["joint"] = learned
        return result


@dataclass
class Review:
    parts: list
    models: dict

    @classmethod
    def learn(cls, images, valid, seed, parts=None):
        if parts is None:
            parts = parts_for(np.stack(images), np.stack(valid), seed)
        if not parts:
            return None
        train = collect(images, parts)
        held = collect(valid, parts)
        models = {}
        for role, crops in train.items():
            if role in held:
                model = Surface.learn(crops, held[role], seed)
                if model is not None:
                    models[role] = model
        return cls(parts, models) if models else None

    def options(self, image, prior):
        if prior.any():
            return dict.fromkeys(MODES, prior)
        out = {name: prior.copy() for name in MODES}
        for role, crops in groups(image, self.parts):
            if role in self.models:
                for x, y, side, crop in crops:
                    for name, mask in self.models[role].masks(crop, side).items():
                        out[name][y : y + side, x : x + side] |= mask
        return out


@dataclass
class Inspector:
    base: object
    review: Review | None

    @classmethod
    def attach(cls, base, images, valid, seed):
        return cls(base, Review.learn(images[:96], valid, seed))

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior if self.review is None else self.review.options(image, prior)["joint"]
        )
