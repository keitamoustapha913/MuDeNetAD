"""Learn which line positions recur in healthy photographs."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .shared_rails import paint, profiles, strips


def encode(strips, shape):
    center = np.array([s.center for s in strips]).reshape(-1, 2)
    x, y = np.array([s.axes[0] for s in strips]).reshape(-1, 2).T
    return torch.tensor(
        np.column_stack([center / shape[::-1] * 2 - 1, x * x - y * y, 2 * x * y]),
        dtype=torch.float32,
    )


@torch.random.fork_rng(devices=[])
def fit(strips, shape, seed):
    torch.manual_seed(seed)
    data = encode(strips, shape)
    net = nn.Sequential(
        nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(400):
        real = data[torch.randint(len(data), (128,))]
        angle = torch.rand(128) * 2 * torch.pi
        fake = torch.column_stack(
            [torch.rand(128, 2) * 2 - 1, angle.cos(), angle.sin()]
        )
        logits = net(torch.cat([real, fake]))[:, 0]
        loss = nn.functional.binary_cross_entropy_with_logits(
            logits, torch.arange(256).lt(128).float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.requires_grad_(False)


def decisions(rows, shape, seed, n):
    strips = [a for r in rows for a in r]
    count = sum(map(len, rows[:n]))
    if not count:
        for row in rows:
            yield np.ones(len(row))
        return
    net = fit(strips[:count], shape, seed)
    scores = net(encode(strips, shape))[:, 0].sigmoid().numpy()
    offset = 0
    for r in rows:
        yield scores[offset : offset + len(r)]
        offset += len(r)


def recurrence(rows, n, width):
    """Count training photos with a similarly oriented line in the same place."""
    refs = [(i, a) for i, r in enumerate(rows[:n]) for a in r]
    if not refs:
        for row in rows:
            yield np.ones(len(row))
        return
    ids, items = zip(*refs)
    ids = np.asarray(ids)
    centers = np.stack([a.center for a in items])
    axes = np.stack([a.axes[0] for a in items])
    for row in rows:
        counts = []
        for a in row:
            near = abs((centers - a.center) @ a.axes[1]) < width / 3
            aligned = abs(axes @ a.axes[0]) > 0.995
            counts.append(len(np.unique(ids[near & aligned])) / n)
        yield np.asarray(counts)


def select(rows, scores, cutoff, held):
    best = [
        max(
            (a for a, p in zip(r, s, strict=True) if p < cutoff),
            key=lambda a: a.overlap,
            default=None,
        )
        for r, s in zip(rows, scores, strict=True)
    ]
    limit = max((a.overlap for a in best[:held] if a is not None), default=np.inf) + 1
    return limit, {
        i: a for i, a in enumerate(best[held:]) if a is not None and a.overlap > limit
    }


def compare(rows, n, held, width, prior, gray, seed):
    scores = list(decisions(rows, prior[0].shape, seed, n))
    for name, evidence, cutoff in [
        ("raw", [np.zeros(len(r)) for r in rows], 1),
        ("count", recurrence(rows, n, width), 0.1),
        ("permissive", scores, 0.99),
        ("learned", scores, 0.5),
    ]:
        limit, hits = select(rows, evidence, cutoff, held)
        masks = list(prior)
        for i, a in hits.items():
            sides, ends = profiles(gray(i), a, width)
            masks[i] = paint(prior[i].shape, a, sides, ends)
        yield name, limit, list(hits), masks


def extract(images, depth, width):
    for image in images:
        yield strips(cv.cvtColor(image, cv.COLOR_BGR2GRAY), depth, width)
