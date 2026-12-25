"""Learn centers of recurring regions without supplying a foreground or count."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .landmark_targets import refine_targets
from .landmarks import LandmarkNet


def thumbnail(image):
    scale = 96 / max(image.shape[:2])
    size = tuple(max(1, round(a * scale)) for a in image.shape[1::-1])
    return cv.resize(image, size, interpolation=cv.INTER_AREA).astype("f") / 255


def features(color):
    gray = cv.cvtColor(color, cv.COLOR_BGR2GRAY)
    saturation = (color.max(2) - color.min(2)) / (color.max(2) + 0.04)
    texture = cv.blur(abs(gray - cv.blur(gray, (5, 5))), (5, 5))
    local = gray / (cv.blur(gray, (25, 25)) + 0.05)
    return np.dstack(
        [color, gray, saturation, texture, local, color - cv.blur(color, (25, 25))]
    )


def interiors(mask):
    """Retain one peak per broad interior and a spare for testing the count."""
    rows = np.zeros((21, 3))
    if mask.all():
        return rows
    d = cv.distanceTransform(mask, cv.DIST_L2, 5)
    y, x = np.where((d == cv.dilate(d, np.ones((3, 3), "uint8"))) & (d > 1.3))
    n = 0
    for i in np.argsort(-d[y, x]):
        radius = d[y[i], x[i]]
        if not radius:
            continue
        rows[n] = x[i], y[i], radius
        n += 1
        if n == len(rows):
            break
        cv.circle(d, (int(x[i]), int(y[i])), round(1.45 * radius), 0, -1)
    return rows


def separate(mask, points):
    # Reject multiple peaks on a single plateau.
    d = cv.distanceTransform(mask, cv.DIST_L2, 5)
    _, labels = cv.connectedComponents(np.uint8(d > 0.8 * points[-1, 2]))
    x, y = points[:, :2].astype(int).T
    ids = labels[y, x]
    return np.all(ids) and len(np.unique(ids)) == len(ids)


def candidates(masks, rows):
    _, h, w = masks.shape
    radii = rows[:, :, 2]
    limit = int(np.percentile((radii > 0).sum(1), 15))
    for k in range(2, min(21, limit + 1)):
        gap = np.quantile(radii[:, k - 1] - radii[:, k], 0.2)
        if gap <= 0.5:
            continue
        loc = rows[:, :k, :2]
        edge = np.minimum(loc, [w - 1, h - 1] - loc).min(2)
        if np.mean(edge < radii[:, :k] * 0.8) > 0.03:
            continue
        drift = np.linalg.norm(
            loc[:, :, None] - np.roll(loc, 1, 0)[:, None], axis=-1
        ).min(2)
        if np.median(drift) < 1:
            continue
        support = np.mean(
            [separate(m, p[:k]) for m, p in zip(masks, rows, strict=True)]
        )
        if support >= 0.65:
            yield gap * np.sqrt(k) * support, k


def proposals(values, q):
    levels = np.quantile(values[:, ::2, ::2], q, axis=(1, 2))
    kernel = np.ones((3, 3), "uint8")
    masks = np.stack(
        [
            cv.morphologyEx(m, cv.MORPH_CLOSE, kernel)
            for m in np.uint8(values > levels[:, None, None])
        ]
    )
    return masks, np.stack([interiors(m) for m in masks])


@dataclass
class Proposal:
    mean: np.ndarray
    scale: np.ndarray
    direction: np.ndarray
    quantile: float
    count: int

    def predict(self, x):
        return proposals(
            ((x - self.mean) / self.scale) @ self.direction, self.quantile
        )[1]

    @classmethod
    def search(cls, x):
        mean = x.mean((0, 1, 2))
        scale = x.std((0, 1, 2)).clip(0.02)
        x = (x - mean) / scale
        axes = np.eye(x.shape[-1])
        # Keep the proposal bank fixed when testing different CNN initializations.
        random = np.random.default_rng(42).normal(size=(48, len(axes)))
        directions = np.vstack(
            [axes, -axes, random, *[axes[4] - f * axes[5] for f in (0.25, 0.5, 1, 2)]]
        ).astype("f")
        best = None
        high = 0
        for direction in directions:
            values = x @ direction
            for q in np.arange(0.7, 0.97, 0.04):
                for score, k in candidates(*proposals(values, q)):
                    if score > high:
                        best = cls(mean, scale, direction, q, k)
                        high = score
        return best


def learn_landmarks(normal, seed, *, refine=False):
    """Only trust a region count that separates on fresh training photographs."""
    if len(normal) >= 36:
        search = np.arange(0, len(normal), len(normal) // 18)[:18]
        check = np.setdiff1d(np.arange(1, len(normal), 4), search)
        if len(check) >= 8:
            images = np.stack([thumbnail(im) for im in normal])
            x = np.stack([features(im) for im in images])
            proposal = Proposal.search(x[search])
            if proposal is not None:
                k = proposal.count
                rows = proposal.predict(x[check])
                gap = np.quantile(rows[:, k - 1, 2], 0.1) - np.quantile(
                    rows[:, k, 2], 0.9
                )
                if gap > 0:
                    rows = proposal.predict(x[::2])
                    targets = (
                        refine_targets(normal[::2], rows, k, images.shape[1:3])
                        if refine
                        else rows
                    )
                    model = AreaNet.fit(images[::2], targets, proposal, seed)
                    if model is not None:
                        model.refined = targets is not rows
                        return model
    return LandmarkNet.learn(normal, seed)


class AreaNet(nn.Module):
    """Distill confident normal interiors into a dense image-to-center predictor."""

    def __init__(self, proposal, radius):
        super().__init__()
        self.proposal = proposal
        self.count = proposal.count
        self.radius = radius

        def layer(i, o, d=1):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=d, dilation=d, bias=False),
                nn.BatchNorm2d(o),
                nn.SiLU(),
            )

        self.net = nn.Sequential(
            layer(3, 12),
            layer(12, 16),
            layer(16, 16, 2),
            layer(16, 16, 4),
            layer(16, 16, 4),
            layer(16, 16, 2),
            layer(16, 12),
            nn.Conv2d(12, 1, 1),
        )

    def forward(self, x):
        return self.net(x.permute(0, 3, 1, 2) * 2 - 1)[:, 0]

    @classmethod
    def fit(cls, images, rows, proposal, seed, steps=400):
        k = proposal.count
        keep = rows[:, k - 1, 2] > np.maximum(
            np.quantile(rows[:, k, 2], 0.9), rows[:, k, 2]
        )
        if keep.sum() < 8:
            return None
        x = torch.from_numpy(images[keep])
        y, u = np.mgrid[: x.shape[1], : x.shape[2]]
        a, b, r = rows[keep, :k].transpose(2, 0, 1)[:, :, :, None, None]
        radius = np.median(r)
        target = torch.from_numpy(
            np.float32(
                np.exp(-((y - b) ** 2 + (u - a) ** 2) / (2 * (radius * 0.36) ** 2)).max(
                    1
                )
            )
        )
        torch.manual_seed(seed)
        net = cls(proposal, radius).to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for step in range(steps):
            if step == steps * 4 // 5:
                opt.param_groups[0]["lr"] = 0.001
            ids = torch.randint(len(x), (8,))
            im = x[ids] * (0.82 + torch.rand(8, 1, 1, 1) * 0.36)
            t = target[ids]
            if step % 2:
                im, t = im.flip(1), t.flip(1)
            if step % 4 < 2:
                im, t = im.flip(2), t.flip(2)
            loss = F.binary_cross_entropy_with_logits(
                net(im), t, pos_weight=torch.tensor(5.0)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()

    @torch.no_grad()
    def locate(self, image, *, linear=False, adjacent=False):
        return self.candidates(image, self.count + 1, linear=linear, adjacent=adjacent)

    @torch.no_grad()
    def candidates(self, image, count, *, linear=False, adjacent=False):
        color = thumbnail(image)
        if linear:
            rows = self.proposal.predict(features(color)[None])[0, :count]
            points = rows[:, :2]
            values = np.where(rows[:, 2] > 0, rows[:, 2], -np.inf)
        else:
            field = self(torch.from_numpy(color[None]))[:, None]
            size = 1 if adjacent else int(np.ceil(self.radius))
            pool = F.max_pool2d(field, 2 * size + 1, 1, size)
            scores, ids = (
                field.masked_fill(field < pool, -torch.inf).flatten().topk(count)
            )
            y, x = np.unravel_index(ids.numpy(), color.shape[:2])
            points = np.stack([x, y], 1)
            values = scores.numpy()
        return (points + 0.5) * np.array(image.shape[1::-1]) / np.array(
            color.shape[1::-1]
        ), values
