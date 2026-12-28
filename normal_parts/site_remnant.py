"""Recheck weak detections against partial views and hard negatives."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .peak_set import gradient, scan
from .site_correspond import compare, embed, normalize, patches, views
from .site_correspond_gate import collect


def examples(images, pop):
    peaks, _ = collect(images, pop)
    return np.stack(
        [
            patches(im, row[:, 1:], 2 * pop.radius)
            for im, row in zip(images, peaks, strict=True)
        ]
    )


def occlude(x, bg):
    n = len(x)
    y, z = torch.meshgrid(
        torch.linspace(-1, 1, x.size(-2)),
        torch.linspace(-1, 1, x.size(-1)),
        indexing="ij",
    )
    a = torch.rand(n, 1, 1, 1) * 2 * torch.pi
    depth = 0.12 + 0.65 * torch.rand(n, 1, 1, 1)
    cover = y * a.sin() + z * a.cos() > depth
    return torch.where(cover, bg, x)


def fit(crops, inventory, seed, hide=True, steps=300):
    k = inventory.pop.count
    x = torch.from_numpy(crops)
    pos = x[:, :k].reshape(-1, 1, 24, 24)
    neg = x[:, k:].reshape(-1, 1, 24, 24)
    teacher = torch.from_numpy(embed(inventory.net, crops[:, :k].copy())).flatten(0, 1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Conv2d(1, 8, 5, stride=2),
            nn.SiLU(),
            nn.Conv2d(8, 16, 3, stride=2),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(256, 32),
            nn.SiLU(),
            nn.Linear(32, teacher.shape[1] + 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(steps):
            i = torch.randint(len(pos), (64,))
            p = views(pos[i])
            q = views(neg[torch.randint(len(neg), (64,))])
            damaged = occlude(p, q)
            if hide:
                p = torch.cat([p[:32], damaged[32:]])
            scores = net(normalize(torch.cat([p, q])))
            loss = (
                F.softplus(-scores[:64, 0]).mean()
                + F.softplus(scores[64:, 0]).mean()
                + F.mse_loss(scores[:64, 1:].tanh(), teacher[i])
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@torch.no_grad()
def responses(net, crops):
    x = torch.from_numpy(crops).reshape(-1, 1, 24, 24)
    y = torch.stack([net(normalize(x.rot90(j, (-1, -2)))) for j in range(4)]).mean(0)
    y = y.view(*crops.shape[:2], -1)
    return y[:, :, 0].numpy(), y[:, :, 1:].tanh().numpy()


def search(images, pop):
    rows = np.stack([scan(gradient(im), pop.radius, 8 * pop.count) for im in images])
    return rows, np.stack(
        [
            patches(im, row[:, 1:], 2 * pop.radius)
            for im, row in zip(images, rows, strict=True)
        ]
    )


def rank(outputs, inv):
    score = np.minimum.reduce([s for s, _ in outputs])
    z = np.mean([v for _, v in outputs], axis=0)
    order = (-score).argsort(1)[:, : inv.pop.count]
    ix = np.arange(len(score))[:, None], order
    return order, score[ix].min(1), compare(inv.bank, z[ix])[:, 1]


@dataclass
class Review:
    nets: tuple
    limits: tuple

    @classmethod
    def learn(cls, train, val, inv, seed):
        crops = examples(train, inv.pop)
        nets = tuple(fit(crops, inv, seed, hide) for hide in (False, True))
        _, x = search(val, inv.pop)
        outputs = [responses(net, x) for net in nets]
        return cls(
            nets,
            tuple(
                rank(group, inv)[2].max()
                for group in ([outputs[0]], [outputs[1]], outputs)
            ),
        )

    def options(self, im, inv, base, matched):
        if not np.array_equal(matched, inv.region):
            return [matched] * 5
        rows, x = search([im], inv.pop)
        outputs = [responses(net, x) for net in self.nets]
        result = []
        for group, limit in zip(
            ([outputs[0]], [outputs[1]], outputs), self.limits, strict=True
        ):
            order, strength, cost = rank(group, inv)
            complete = strength[0] > 1 and cost[0] <= limit
            result.append(base if complete else matched)
        if not complete:
            return result + [matched, matched]
        local = base.astype(np.uint8)
        for peak, x0, y0 in rows[0, order[0]]:
            if peak <= inv.pop.cutoff:
                cv.circle(
                    local,
                    (round(float(x0)), round(float(y0))),
                    2 * inv.pop.radius,
                    1,
                    -1,
                )
        local = local.astype(bool)
        deficit = rows[0, inv.pop.count - 1, 0] <= inv.pop.cutoff
        return result + [local, local if deficit else matched]
