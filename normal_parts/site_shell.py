"""Recognize enlarged versions of normal compact objects from radial appearance."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .peak_set import gradient, scan


def profiles(im, centers, radii):
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    angle = np.arange(64) * np.pi / 32
    r = radii[:, None, None] * np.linspace(0, 1.8, 46)[None, :, None]
    x = centers[:, 0, None, None] + r * np.cos(angle)
    y = centers[:, 1, None, None] + r * np.sin(angle)
    v = (
        cv.remap(
            gray,
            x.astype("f").reshape(len(centers), -1),
            y.astype("f").reshape(len(centers), -1),
            cv.INTER_LINEAR,
        )
        .reshape(len(centers), 46, 64)
        .astype("f")
    )
    a = (v - v.mean((1, 2), keepdims=True)) / v.std((1, 2), keepdims=True).clip(8)
    return np.stack(
        [a.mean(2), a.std(2), np.abs(np.diff(a, axis=1, prepend=a[:, :1])).mean(2)], 1
    )


def candidates(edges, pop):
    return np.concatenate(
        [
            scan(edges, round(pop.radius * f), pop.count + 2)
            for f in (1.35, 1.6, 2.4, 2.9)
        ]
    )


def samples(train, pop):
    pos = []
    neg = []
    for im in train:
        edges = gradient(im)
        normal = scan(edges, pop.radius, pop.count)[:, 1:]
        proposals = candidates(edges, pop)
        pos.append(profiles(im, normal, np.full(len(normal), 2 * pop.radius)))
        neg.append(
            profiles(im, proposals[:, 1:], np.full(len(proposals), 4 * pop.radius))
        )
    return np.concatenate(pos), np.concatenate(neg)


def fit(sets, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        pos, neg = map(torch.from_numpy, sets)
        net = nn.Sequential(
            nn.Flatten(), nn.Linear(138, 48), nn.SiLU(), nn.Linear(48, 1)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        target = torch.arange(128) < 64
        for _ in range(300):
            x = torch.cat([v[torch.randint(len(v), (64,))] for v in (pos, neg)])
            z = net(x + torch.randn_like(x) * 0.04).flatten()
            loss = nn.functional.binary_cross_entropy_with_logits(z, target.float())
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def proposals(im, pop, nets):
    edges = gradient(im)
    row = candidates(edges, pop)
    vote_rows = row[len(row) // 2 :]
    extra = [scan(edges, round(pop.radius * f), pop.count + 2) for f in (1, 1.2)]
    row = np.concatenate([*extra, row])
    scales = np.arange(1.7, 3.31, 0.2)
    centers = np.repeat(row[:, 1:], len(scales), axis=0)
    radii = np.tile(scales, len(row)) * 2 * pop.radius
    x = torch.from_numpy(profiles(im, centers, radii))
    for key, net in nets.items():
        scores = net(x).flatten().numpy()
        i = scores.argmax()
        yield key, float(scores[i]), centers[i], radii[i]
    group = vote_rows
    i = group[:, 0].argmax()
    yield (
        "vote",
        float(group[i, 0]),
        group[i, 1:],
        pop.radius * (4.8 if i < len(group) // 2 else 5.8),
    )


def outline(shape, center, radius, inner=0.55):
    y, x = np.ogrid[: shape[0], : shape[1]]
    dist = (x - center[0]) ** 2 + (y - center[1]) ** 2
    return (dist <= radius**2) & (dist >= (radius * inner) ** 2)


def refine(im, center, radius):
    """Locate a pair of boundary responses around the proposed center."""
    angle = np.arange(128) * np.pi / 64
    r = np.arange(0, 2.1 * radius)[:, None]
    x = center[0] + r * np.cos(angle)
    y = center[1] + r * np.sin(angle)
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    v = cv.remap(gray, x.astype("f"), y.astype("f"), cv.INTER_LINEAR).astype("f")
    edge = np.abs(v[2:] - v[:-2]).mean(1)
    distances = np.arange(1, len(edge) + 1)
    first = distances[:, None]
    second = distances[None, :]
    valid = (
        (first >= radius * 0.3)
        & (first <= radius * 0.85)
        & (second >= radius * 0.85)
        & (second - first >= radius * 0.2)
        & (second <= radius * 2)
    )
    product = np.where(valid, edge[:, None] * edge[None, :] / np.sqrt(second), 0)
    if not product.any():
        return outline(im.shape[:2], center, radius)
    a, b = np.unravel_index(product.argmax(), product.shape)
    return outline(im.shape[:2], center, distances[b], distances[a] / distances[b])


def inspect(train, val, photos, prior, seed):
    from .site_route import discover_route

    mode, pop, _ = discover_route(train, val)
    if mode != "mobile":
        yield from prior
        return
    key = str(seed)
    nets = {key: fit(samples(train, pop), int(seed))}
    limit = max(next(proposals(im, pop, nets))[1] for im in val)
    for im, old in zip(photos, prior, strict=True):
        _, v, center, radius = next(proposals(im, pop, nets))
        yield refine(im, center, radius) if v > limit else old
