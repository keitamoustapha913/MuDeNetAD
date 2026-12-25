"""Predict component appearance from location, other components and surrounding pixels."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def observe(image, row, radius):
    points = row[:-1, :2]
    if len(points) < 2:
        raise ValueError("Need at least two component locations")
    distances = np.abs(points[:, None] - points).max(2)
    separation = distances[np.triu_indices(len(points), k=1)].min()
    r = min(max(2, round(radius)), int((separation - 2) // 2))
    if r < 1:
        raise ValueError("Cannot separate landmark crops")
    visible = np.ones(image.shape[:2], np.uint8)
    patches = []
    for point in points:
        patch = cv.getRectSubPix(image, (2 * r, 2 * r), tuple(np.float32(point)))
        patches.append(cv.resize(patch, (6, 6), interpolation=cv.INTER_AREA).flatten())
        cv.rectangle(
            visible,
            tuple(np.floor(point - r).astype(int)),
            tuple(np.ceil(point + r).astype(int)),
            0,
            -1,
        )
    # Exclude complete crop footprints before pooling the surrounding material.
    edges = [np.linspace(0, n, 5, dtype=int) for n in image.shape[:2]]
    exterior = np.float32(
        [
            cv.mean(image[y:Y, x:X], mask=visible[y:Y, x:X])[:3]
            for y, Y in zip(edges[0][:-1], edges[0][1:], strict=True)
            for x, X in zip(edges[1][:-1], edges[1][1:], strict=True)
        ]
    )
    return (
        np.float32(patches),
        np.float32(points / image.shape[1::-1]),
        exterior.flatten(),
    )


def stack(samples):
    return tuple(torch.from_numpy(np.stack(x)) for x in zip(*samples, strict=True))


class ContextEncoder(nn.Module):
    def __init__(self, width, exterior, mode):
        super().__init__()
        if mode not in ("position", "scene", "peers", "all"):
            raise ValueError(mode)
        self.mode = mode
        self.appearance = nn.Sequential(
            nn.Linear(width, 48), nn.SiLU(), nn.Linear(48, 24)
        )
        self.peer = nn.Sequential(
            nn.Linear(width + 2, 48), nn.SiLU(), nn.Linear(48, 24)
        )
        self.scene = nn.Sequential(
            nn.Linear(exterior, 32), nn.SiLU(), nn.Linear(32, 24)
        )
        self.query = nn.Sequential(nn.Linear(50, 48), nn.SiLU(), nn.Linear(48, 24))

    def forward(self, patch, pos, scene):
        peers = self.peer(torch.cat((patch, pos), -1))
        others = peers.sum(1, keepdim=True) - peers
        background = self.scene(scene)[:, None].expand_as(others)
        context = torch.cat(
            (
                pos,
                others if self.mode in ("peers", "all") else torch.zeros_like(others),
                background
                if self.mode in ("scene", "all")
                else torch.zeros_like(others),
            ),
            dim=-1,
        )
        return F.normalize(self.appearance(patch), dim=-1), F.normalize(
            self.query(context), dim=-1
        )


@dataclass
class SetContext:
    net: ContextEncoder
    stats: list
    bank: torch.Tensor

    @classmethod
    def learn(cls, samples, seed, mode, steps=450):
        torch.manual_seed(seed)
        stats = []
        for x in samples:
            axes = tuple(range(x.ndim - 1))
            stats.append(
                (x.mean(axes), x.std(axes).clamp_min(0.05 if x.shape[-1] == 2 else 4))
            )
        data = [(x - a) / b for x, (a, b) in zip(samples, stats, strict=True)]
        n, k, width = data[0].shape
        net = ContextEncoder(width, data[2].shape[-1], mode)
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(steps):
            ids = torch.randint(n, (64,))
            pick = torch.randint(k, (64,))
            tokens = [v[ids] for v in data]
            tokens[0] = F.dropout(tokens[0], 0.25)
            tokens[2] = F.dropout(tokens[2], 0.25)
            a, b = net(*tokens)
            order = torch.arange(len(ids))
            logits = b[order, pick] @ a[order, pick].T * 8
            loss = F.cross_entropy(logits, order)
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            bank = net(*data)[0].flatten(0, 1)
        return cls(net, stats, bank)

    @torch.no_grad()
    def scores(self, samples):
        data = [(x - a) / b for x, (a, b) in zip(samples, self.stats, strict=True)]
        a, b = self.net(*data)
        normalizer = torch.logsumexp(8 * b @ self.bank.T, dim=-1) - np.log(
            len(self.bank)
        )
        return normalizer - 8 * (a * b).sum(-1)


def select(models, validation):
    """Select by mean held-out log compatibility with normal components."""
    return min(models, key=lambda mode: models[mode].scores(validation).mean().item())
