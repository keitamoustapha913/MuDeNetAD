"""Verify both ends of a candidate with a network trained on normal outlines."""

import numpy as np
import torch
from torch import nn


def aligned(x, length, scale):
    """Resample each candidate with a small amount of surrounding context."""
    u = 4 + np.linspace(-0.12, 1.12, 40)[None] * length[:, None] * 24 / scale
    u = np.clip(u, 0, x.shape[-1] - 1)
    lo = np.floor(u).astype(int)
    hi = np.minimum(lo + 1, x.shape[-1] - 1)
    a = np.take_along_axis(x, lo[:, None], 2)
    b = np.take_along_axis(x, hi[:, None], 2)
    return (a + (u - lo)[:, None] * (b - a)).astype("f")


def tips(x):
    """Crops occur in opposite-direction pairs. Keep the two end neighborhoods."""
    return np.concatenate([x[:, :, :20], x[np.arange(len(x)) ^ 1, :, :20]], axis=2)


def training(view, expected, *, local=False):
    r, origin, direction, x = view
    length = r[:, 0]
    near = np.abs(length[:, None] - expected).min(1) < expected.min() * 0.05
    width = x[:, :, 5:9].mean((1, 2))
    forward = width > width[np.arange(len(x)) ^ 1]
    ids = np.flatnonzero(near & forward)
    if not len(ids):
        return None
    scale = expected.min()
    end = origin + direction * length[:, None]

    def distance(points):
        return np.linalg.norm(points[:, None] - points[ids], axis=2)

    same = np.maximum(distance(origin), distance(end)) < scale * 0.12
    chosen = ids[same.sum(0) >= 3]
    if not len(chosen):
        return None
    other = np.flatnonzero(~same.any(1))
    if local:
        both = tips(x)
        # Shift the second window into the part, keeping a valid first end.
        fake = np.concatenate([x[chosen, :, :20], x[chosen ^ 1, :, 6:26]], axis=2)
        return both[chosen], fake, both[other]
    return x[chosen], length[chosen], aligned(x[other], length[other], scale)


def fit(samples, scale, seed, *, local=False):
    crops, length, other = [np.concatenate(col) for col in zip(*samples, strict=True)]
    if local:
        pos, fake = crops, length
    else:
        pos = aligned(crops, length, scale)
        rng = np.random.default_rng(seed)
        jitter = rng.uniform(0.18, 0.45, len(length)) * rng.choice([-1, 1], len(length))
        fake = aligned(crops, length * (1 + jitter), scale)
    banks = [torch.from_numpy(a) for a in (pos, other, fake)]
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Conv2d(1, 8, 3, 2, padding=1),
            nn.SiLU(),
            nn.Conv2d(8, 16, 3, 2, padding=1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(16 * 5 * 10, 1),
        )
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.004)
        for step in range(400):
            data = torch.cat(
                [
                    v[torch.randint(len(v), (n,))]
                    for v, n in zip(banks, (48, 24, 24), strict=True)
                ]
            )[:, None]
            if step % 2:
                data = data.flip(2)
            logits = net(data + 0.06 * torch.randn_like(data)).flatten()
            loss = (
                nn.functional.softplus(-logits[:48]).mean()
                + nn.functional.softplus(logits[48:]).mean()
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return net.eval()


@torch.no_grad()
def measure(view, net, scale, *, local=False):
    r, origin, direction, x = view
    if not len(r):
        return [], None
    inputs = torch.from_numpy(tips(x) if local else aligned(x, r[:, 0], scale))[:, None]
    weights = ((net(inputs) + net(inputs.flip(2))) * 0.5).flatten().numpy()
    chosen = []
    for i in np.argsort(-weights):
        if any(
            min(
                np.linalg.norm(origin[i] - origin[j]),
                np.linalg.norm(r[i, 2:4] - r[j, 2:4]),
            )
            < scale * 0.36
            for j in chosen
        ):
            continue
        chosen.append(i)
        if len(chosen) == 2:
            break
    return [(float(weights[i]), r[i, 0], origin[i], direction[i]) for i in chosen], (
        weights,
        r,
        origin,
    )
