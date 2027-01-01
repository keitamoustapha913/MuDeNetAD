"""Learn whether a weak inventory candidate resembles a damaged object."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from moving_evidence import SIDE, candidates, tensor


def corrupt(x):
    n = len(x)
    axis = torch.linspace(-1, 1, SIDE)
    y, z = torch.meshgrid(axis, axis, indexing="ij")
    a = torch.rand(n, 1, 1) * 2 * torch.pi
    offset = torch.rand(n, 1, 1) * 0.55 - 0.18
    edge = z * a.cos() + y * a.sin() > offset
    disk = (z**2 + y**2) < (0.19 + 0.38 * torch.rand(n, 1, 1)) ** 2
    mode = torch.randint(3, (n, 1, 1))
    region = torch.where(
        mode == 0, edge, torch.where(mode == 1, disk, z * z + y * y < 0.56)
    )
    low = x.flatten(2).quantile(0.2, dim=2)[:, :, None, None]
    high = x.flatten(2).quantile(0.92, dim=2)[:, :, None, None]
    value = torch.where((mode == 1)[:, None], high, low)
    alpha = 0.7 + 0.3 * torch.rand(n, 1, 1, 1)
    altered = x + region[:, None] * alpha * (value - x)
    target = region & ((altered - x).abs().mean(1) > 0.12)
    return altered, target


class Damage(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(3, 12, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(12, 24, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, 1, 1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(864, 96),
            nn.SiLU(),
        )
        self.head = nn.Linear(96, 3 + SIDE * SIDE)

    def forward(self, x):
        pred = self.head(self.body(x))
        return pred[:, :3], pred[:, 3:].reshape(-1, SIDE, SIDE)


@torch.random.fork_rng(devices=[])
def fit(bank, k, seed, steps=700):
    torch.manual_seed(seed)
    net = Damage()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    for _ in range(steps):
        ids = torch.randint(len(bank), (32,))
        pos = bank[ids, torch.randint(k, (32,))]
        neg = bank[ids, torch.randint(k, bank.shape[1], (32,))]
        bad, mask = corrupt(pos)
        x = torch.cat([pos, neg, bad])
        target = torch.cat(
            [torch.zeros_like(mask), torch.zeros_like(mask), mask]
        ).float()
        turns = int(torch.randint(4, ()))
        logits, out = net(x.rot90(turns, (-1, -2)))
        loss = F.cross_entropy(
            logits, torch.arange(3).repeat_interleave(32)
        ) + 4 * F.binary_cross_entropy_with_logits(
            out, target.rot90(turns, (-1, -2)), pos_weight=torch.tensor(5.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def measure(net, tiles):
    logits, masks = zip(*(net(tiles.rot90(t, (-1, -2))) for t in range(4)), strict=True)
    scores = torch.stack(logits).mean(0)
    margin = scores[:, 2] - scores[:, :2].max(1).values
    outlines = (
        torch.stack([m.rot90(-i, (-1, -2)) for i, m in enumerate(masks)])
        .mean(0)
        .sigmoid()
    )
    return margin.numpy(), outlines.numpy()


def project(field, point, shape, width):
    x, y = np.rint(point[:2]).astype(int)
    shift = np.float32([[1, 0, x - width // 2], [0, 1, y - width // 2]])
    return cv.warpAffine(cv.resize(field, (width, width)), shift, shape[::-1])


class Review:
    def __init__(self, space, bank, held, seed):
        self.search = space.search
        self.net = fit(bank, self.search.count, seed)
        self.width = 4 * round(self.search.outer * max(space.area.shape) / 192) + 1
        self.limit = max(self.evaluate(row)[0] for row in held)

    def evaluate(self, tiles):
        margins, masks = measure(self.net, tiles)
        i = int(margins.argmax())
        return float(margins[i]), i, masks[i]

    def proposal(self, image):
        points, tiles = candidates(image, self.search)
        value, i, field = self.evaluate(tensor(tiles))
        return value, i, project(field, points[i], image.shape[:2], self.width)


def decision(value, index, count, limit, area, width, footprint):
    """Distinguish a discarded damaged candidate from a counted replacement."""
    if area > count * width**2:
        if index >= count and value > 0:
            return "damage"
        if footprint > width**2 / 4:
            return "flow"
    elif value > limit:
        return "damage"
    return "prior"


class DamageReview:
    """Optional review after the shared inspector and local flow."""

    def __init__(self, base, model):
        self.base = base
        self.model = model

    @classmethod
    def learn(cls, train, valid, seed):
        from moving_inspector import collect
        from normal_parts.shared_local_flow import FlowReview

        base = FlowReview.learn(train, valid, seed)
        if base.inspector.route != "mobile":
            return cls(base, None)
        space = base.inspector.model.inspector.space
        bank, held = [collect(images, space.search)[1] for images in (train, valid)]
        return cls(base, Review(space, bank, held, seed))

    def predict(self, image):
        from normal_parts.material_patch import features

        prior = self.base.predict(image)
        if self.model is None:
            return prior
        m = self.model
        count = m.search.count
        area = prior.sum()
        broad = area > count * m.width**2
        value, index, field = m.proposal(image)
        flow = (
            dict(self.base.flow.options(features(image), prior.shape)) if broad else {}
        )
        footprint = flow["02"].sum() if "02" in flow else 0
        choice = decision(value, index, count, m.limit, area, m.width, footprint)
        if choice == "damage":
            return field > (0.5 if broad else 0.8)
        return flow["05"] if choice == "flow" else prior
