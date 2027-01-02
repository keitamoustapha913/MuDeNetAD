"""Learn missing material on recurring parts and distinguish nearby occluders."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_roaming as roaming
from .shared_overlay_detail import Inspector as Previous


def crops(image, moving):
    """Include the surroundings of each learned template in the crop."""
    thumb = roaming.thumb(image)
    _, centers = roaming.dense(moving.net, [thumb], moving.template)
    scale = np.array(image.shape[:2]) / thumb.shape
    side = round(1.5 * len(moving.template) * scale.mean())
    result = []
    for pos in centers[0, : moving.count]:
        y, x = np.rint((pos + 0.5) * scale).astype(int) - side // 2
        if min(x, y) >= 0 and y + side <= len(image) and x + side <= image.shape[1]:
            result.append((x, y, image[y : y + side, x : x + side].copy()))
    return result


@torch.random.fork_rng(devices=[])
def train(bank, seed):
    """Train against synthetic losses and penalize the strongest clean responses."""
    torch.manual_seed(seed)
    x = torch.tensor(np.stack(bank), dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    median = x.mean(1).median(0).values
    ref = median - median.median()
    net = nn.Sequential(
        nn.Conv2d(4, 12, 5, 2, 2),
        nn.BatchNorm2d(12),
        nn.SiLU(),
        nn.Conv2d(12, 16, 3, padding=1),
        nn.BatchNorm2d(16),
        nn.SiLU(),
        nn.Conv2d(16, 16, 3, padding=2, dilation=2),
        nn.BatchNorm2d(16),
        nn.SiLU(),
        nn.Conv2d(16, 16, 3, padding=4, dilation=4),
        nn.BatchNorm2d(16),
        nn.SiLU(),
        nn.Conv2d(16, 16, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(16, 1, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    n = 12
    h, w = median.shape
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    points = torch.nonzero(ref > ref.max() * 0.45)
    if not len(points):
        return None
    for j in range(650):
        a = x[torch.randint(len(x), (n,))].rot90(j % 4, (-1, -2))
        y, z = points[torch.randint(len(points), (n,))].T[:, :, None, None]
        theta = torch.rand(n, 1, 1) * np.pi
        u = (yy - y) * theta.cos() + (xx - z) * theta.sin()
        v = (yy - y) * theta.sin() - (xx - z) * theta.cos()
        dist = (u / (3 + torch.rand(n, 1, 1) * 12)) ** 2 + (
            v / (1.5 + torch.rand(n, 1, 1) * 8)
        ) ** 2
        m = dist < 1
        m[:4] = False
        fill = a[:, :, :6, :6].mean((2, 3), keepdim=True).clamp(max=0.32) * (
            0.35 + torch.rand(n, 1, 1, 1) * 0.65
        )
        alpha = nn.functional.avg_pool2d(m.float()[:, None], 3, 1, 1)
        b = a * (1 - alpha) + fill * alpha
        label = m & ((a - fill).mean(1) > 0.13) & (ref > ref.max() * 0.08)
        inp = torch.cat([b * 2 - 1, ref[None, None].expand(n, -1, -1, -1)], 1)
        out = net(inp)[:, 0]
        loss = nn.functional.binary_cross_entropy_with_logits(
            out, label[:, ::2, ::2].float(), pos_weight=torch.tensor(12.0)
        )
        loss = (
            loss
            + 0.02 * nn.functional.softplus(out[:4].flatten(1).topk(4, 1).values).mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval(), ref


@torch.no_grad()
def response(model, crops):
    net, ref = model
    x = (
        torch.tensor(np.stack(crops), dtype=torch.float32).permute(0, 3, 1, 2) / 127.5
        - 1
    )
    vals = []
    for i in range(4):
        a = torch.cat(
            [x.rot90(i, (-1, -2)), ref[None, None].expand(len(x), -1, -1, -1)], 1
        )
        vals.append(net(a)[:, 0].rot90(-i, (-1, -2)))
    return torch.stack(vals).mean(0).numpy()


def synth(c, ref, rng):
    y, x = rng.choice(np.argwhere(ref > ref.max() * 0.45))
    dy, dx = np.ogrid[-y : len(c) - y, -x : len(c) - x]
    angle = rng.uniform(0, np.pi)
    u = dx * np.cos(angle) + dy * np.sin(angle)
    v = dy * np.cos(angle) - dx * np.sin(angle)
    m = (u / rng.uniform(3, 15)) ** 2 + (v / rng.uniform(1.5, 10)) ** 2 < 1
    fill = np.minimum(c[:6, :6].mean((0, 1)), 0.32 * 255) * rng.uniform(0.35, 1)
    alpha = cv.blur(m.astype("f"), (3, 3))[..., None]
    truth = m & ((c - fill).mean(2) > 0.13 * 255) & (ref > ref.max() * 0.08)
    return np.clip(c * (1 - alpha) + fill * alpha, 0, 255).astype("B"), truth


def patch(c, z):
    """Orient a local window so the direction away from the part points right."""
    z = cv.blur(z, (3, 3))
    y, x = np.unravel_index(z.argmax(), z.shape)
    x, y = x * 2 + 0.5, y * 2 + 0.5
    u = x - (len(c) - 1) * 0.5
    v = y - (len(c) - 1) * 0.5
    theta = np.arctan2(v, u)
    dy, dx = np.mgrid[-16:16, -12:20]
    i = x + dx * np.cos(theta) - dy * np.sin(theta)
    j = y + dx * np.sin(theta) + dy * np.cos(theta)
    a = cv.remap(c, i.astype("f"), j.astype("f"), cv.INTER_LINEAR).mean(2).astype("f")
    return a


def features(data):
    scores = np.array([v[0] for v in data], "f")
    x = np.stack([v[1] for v in data])
    z = torch.tensor(x)[:, None]
    a = nn.functional.avg_pool2d(z, 4).flatten(1) / 100
    b = (
        nn.functional.avg_pool2d(
            abs(z - nn.functional.avg_pool2d(z, 5, 1, 2, count_include_pad=False)), 4
        ).flatten(1)
        / 10
    )
    a = torch.cat([a, b], 1)
    return torch.cat([a, torch.tensor(scores)[:, None].expand(-1, 8) / 5], 1)


@torch.random.fork_rng(devices=[])
def reviewer(neg, pos, seed):
    x = features(neg + pos)
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(x.shape[1], 32), nn.SiLU(), nn.Linear(32, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for j in range(400):
        ids = torch.cat(
            (torch.randint(len(neg), (32,)), torch.randint(len(neg), len(x), (32,)))
        )
        y = net(x[ids]).flatten()
        loss = nn.functional.binary_cross_entropy_with_logits(
            y, (ids >= len(neg)).float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def proposal(c, z):
    return float(cv.blur(z, (3, 3)).max()), patch(c, z)


def examples(model, bank, seed):
    rng = np.random.default_rng(seed)
    pairs = [synth(c, model[1].numpy(), rng) for c in bank * 2]
    for i in range(0, len(pairs), 16):
        batch = pairs[i : i + 16]
        fields = response(model, [c for c, _ in batch])
        for (c, m), z in zip(batch, fields, strict=True):
            if m.any():
                yield proposal(c, z), z, m


@torch.no_grad()
def votes(nets, rows):
    """Average both orientations for each reviewer before comparing reviewers."""
    a = features(rows)
    b = features([(s, c[::-1]) for s, c in rows])
    return np.stack([((net(a) + net(b)) / 2).numpy().ravel() for net in nets])


def outline(z, side):
    _, labels = cv.connectedComponents((z > 0).astype("B"))
    center = np.unravel_index(cv.blur(z, (3, 3)).argmax(), z.shape)
    region = (labels == labels[center]) & (labels > 0)
    return cv.resize(region.astype("f"), (side, side)) > 0.5


@dataclass
class Check:
    moving: roaming.Moving
    model: tuple
    nets: list
    limits: dict
    methods = ("prior", "peak", "average", "joint")

    @classmethod
    def learn(cls, images, valid, seed):
        moving = roaming.Moving.learn(images, valid, seed)
        if moving is None:
            return None
        groups = [crops(im, moving) for im in [*images, *valid]]
        if any(len(row) != moving.count for row in groups):
            return None
        bank = [c for row in groups[: len(images)] for _, _, c in row]
        model = train(bank, seed)
        if model is None:
            return None
        negative = []
        for row in groups:
            tiles = [c for _, _, c in row]
            negative.extend(
                proposal(c, z)
                for c, z in zip(tiles, response(model, tiles), strict=True)
            )
        positive = [p for p, _, _ in examples(model, bank, seed + 1234)]
        if not positive:
            return None
        nets = [reviewer(negative, positive, seed + i) for i in range(3)]
        check = cls(moving, model, nets, {})
        check.limits = {
            name: values.max() for name, values in check.scores(negative).items()
        }
        return check

    def scores(self, rows):
        values = votes(self.nets, rows)
        return {
            "peak": np.array([s for s, _ in rows]),
            "average": values.mean(0),
            "joint": np.median(values, axis=0),
        }

    def options(self, image, prior):
        result = dict.fromkeys(self.methods, prior)
        if prior.any():
            return result
        group = crops(image, self.moving)
        if not group:
            return result
        tiles = [c for _, _, c in group]
        fields = response(self.model, tiles)
        proposals = [proposal(c, z) for c, z in zip(tiles, fields, strict=True)]
        for name, values in self.scores(proposals).items():
            for i in np.flatnonzero(values > self.limits[name]):
                if result[name] is prior:
                    result[name] = prior.copy()
                x, y, c = group[i]
                side = len(c)
                result[name][y : y + side, x : x + side] |= outline(fields[i], side)
        return result


@dataclass
class Inspector:
    base: Previous
    check: Check | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        return cls(
            Previous.learn(sources, images, valid, seed),
            Check.learn(images, valid, seed),
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior if self.check is None else self.check.options(image, prior)["joint"]
        )
