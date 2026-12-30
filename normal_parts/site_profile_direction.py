"""Learn which direction leaves an attachment when two profiles cross."""

import numpy as np
import torch
from torch import nn

from . import extent_dense as dense


def conflict(rec, scale):
    pts = rec[2][:2, 24, 5]
    d = np.linalg.norm(rec[2][:2, 24] - pts[::-1, None], axis=-1)
    return (
        np.where(
            (np.arange(d.shape[1]) >= 5) & (np.arange(d.shape[1]) < rec[1][:2, None]),
            d,
            np.inf,
        ).min(1)
        < scale
    )


def views(im, pts, scale):
    angles = np.broadcast_to(np.arange(0, 360, 3), (len(pts), 120))
    patches, _ = dense.sample(im, pts, scale, angles)
    x = torch.from_numpy(patches).float() / 128 - 1
    x = x - x.mean(2, keepdim=True)
    return x


@torch.random.fork_rng(devices=[])
def direction(images, pairs, scale, seed, steps=300):
    """Rank rotations using the endpoints of healthy contours as supervision."""
    torch.manual_seed(seed)
    start, end = pairs.transpose(2, 0, 1, 3)
    unit = (end - start) / np.linalg.norm(end - start, axis=2, keepdims=True)
    centers = start + unit * scale * 0.65
    target = torch.tensor(
        np.rad2deg(np.arctan2(unit[:, :, 1], unit[:, :, 0])).reshape(-1, 1)
    ).float()
    delta = (torch.arange(120) * 3 - target + 180) % 360 - 180
    label = torch.softmax(-0.5 * (delta / 4) ** 2, dim=1)
    x = torch.cat([views(im, p, scale) for im, p in zip(images, centers, strict=True)])
    net = nn.Sequential(nn.Flatten(-2), nn.Linear(510, 32), nn.SiLU(), nn.Linear(32, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for _ in range(steps):
        ix = torch.randint(len(x), (16,))
        z = x[ix]
        z = torch.roll(z, int(torch.randint(-2, 3, ())), 2)
        if torch.rand(()) > 0.5:
            z = z.flip(2)
        loss = nn.functional.cross_entropy(net(z).squeeze(-1), label[ix])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def redirect(im, record, detector, net, expected):
    """Reconsider a single crossing only when the other length is accounted for."""
    from .site_profile_completion import project

    scale = detector[3]
    crossing = conflict(record, scale)
    if crossing.sum() != 1:
        return None
    k = int(crossing.argmax())
    tolerance = np.ptp(expected) / 6
    if abs(record[1][1 - k] - expected[1]) > tolerance:
        return None
    pts = record[2][:2, 24, 5]
    angles = net(views(im, pts, scale)).squeeze(-1).argmax(1).numpy() * 3
    strips, grid = dense.sample(im, pts, scale, angles[:, None], compact=False)
    ends = dense.measure(detector[2], strips[:, 0])
    if (
        abs(ends[1 - k] - expected[1]) > tolerance
        or not 5 < ends[k] < expected[0] - tolerance
    ):
        return None
    if conflict((None, ends, grid[:, 0]), scale).any():
        return None
    cols = np.arange(grid.shape[-2])
    missing = (cols >= ends[k]) & (cols < expected[0])
    return project(grid[k : k + 1, 0], missing[None], detector[4], im.shape[:2])
