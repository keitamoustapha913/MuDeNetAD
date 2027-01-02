"""Predict missing silhouette pixels by cutting synthetic holes into healthy supports."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def reduced(mask):
    return cv.resize(
        mask.astype("f"), None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA
    )


def reference(train):
    mean = train.mean(0)
    inside = (mean > 0.5).astype("B")
    signed = cv.distanceTransform(inside, cv.DIST_L2, 5) - cv.distanceTransform(
        1 - inside, cv.DIST_L2, 5
    )
    return np.stack([mean, signed.clip(-12, 12) / 12, train.min(0), train.max(0)])


def examples(x, ref, seed, count=1600, side=48):
    rng = np.random.default_rng(seed)
    y, u = np.where(np.abs(ref[1]) <= 1 / 12)
    out = []
    truth = []
    yy, xx = np.mgrid[:side, :side]
    for _ in range(count):
        j = rng.integers(len(y))
        cy, cx = y[j], u[j]
        top = np.clip(cy - side // 2 + rng.integers(-8, 9), 0, x.shape[1] - side)
        left = np.clip(cx - side // 2 + rng.integers(-8, 9), 0, x.shape[2] - side)
        cut = np.s_[top : top + side, left : left + side]
        old = x[rng.integers(len(x))][cut]
        a = rng.uniform(0, np.pi)
        v = yy - cy + top - rng.uniform(-7, 7)
        w = xx - cx + left - rng.uniform(-7, 7)
        i = (v * np.cos(a) + w * np.sin(a)) / rng.uniform(1, 10)
        k = (w * np.cos(a) - v * np.sin(a)) / rng.uniform(2, 18)
        removed = (
            (np.abs(i) ** 2 + np.abs(k) ** 2 < 1) * old
            if rng.random() < 0.8
            else np.zeros_like(old)
        )
        out.append(np.concatenate([(old - removed)[None], ref[(slice(None),) + cut]]))
        truth.append(removed)
    return torch.from_numpy(np.stack(out)), torch.from_numpy(np.stack(truth))[:, None]


@torch.random.fork_rng(devices=[])
def fit(x, ref, seed, steps=300):
    torch.manual_seed(seed)
    inputs, targets = examples(x, ref, seed)
    net = nn.Sequential(
        nn.Conv2d(5, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, padding=4, dilation=4),
        nn.SiLU(),
        nn.Conv2d(12, 8, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(8, 1, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    for j in range(steps):
        ids = torch.randint(len(inputs), (16,))
        pred = net(inputs[ids].rot90(j % 4, (-1, -2)))
        target = targets[ids].rot90(j % 4, (-1, -2))
        loss = F.binary_cross_entropy_with_logits(
            pred, target, pos_weight=torch.tensor(3.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.requires_grad_(False)


def predict(net, x, ref):
    batch = torch.tensor(
        np.concatenate([x[:, None], np.broadcast_to(ref, (len(x), *ref.shape))], 1)
    )
    return (
        torch.cat(
            [
                sum(net(v.rot90(j, (-1, -2))).rot90(-j, (-1, -2)) for j in range(4)) / 4
                for v in batch.split(8)
            ]
        )[:, 0]
        .sigmoid()
        .numpy()
    )


def extend(anchor, prob):
    """Keep only predicted cuts connected to a confirmed loss."""
    if not anchor.any():
        return anchor
    mask = cv.resize(prob, anchor.shape[::-1]) > 0.5
    _, labels = cv.connectedComponents((mask | anchor).astype("B"))
    return np.isin(labels, np.unique(labels[anchor]))


def options(prior, loss, edge, prob, limit):
    yield "prior", prior
    yield (
        "unguarded",
        cv.resize(prob, prior.shape[::-1]) > 0.5
        if cv.blur(prob, (3, 3)).max() > limit
        else prior,
    )
    yield "footprint", loss if loss.any() else prior
    anchor = loss if loss.any() else edge if not prior.any() else np.zeros_like(prior)
    yield "profile", anchor if anchor.any() else prior
    yield "union", prior | extend(anchor, prob)
    yield "connected", extend(anchor, prob) if anchor.any() else prior
