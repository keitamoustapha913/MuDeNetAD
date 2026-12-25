"""Estimate the area of each missing role from repeated landmark positions."""

import cv2 as cv
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from torch import nn
from torch.nn import functional as F


def align(rows, inventory):
    good = rows[
        (rows[:, -2, 2] >= inventory.threshold) & (rows[:, -1, 2] < inventory.threshold)
    ]
    return np.stack(
        [
            r[linear_sum_assignment(cdist(inventory.centers, r[:-1, :2]))[1], :2]
            for r in good
        ]
    )


def jitter(points, radius, rng, copies):
    shape = (len(points), copies, points.shape[1], 1)
    angle = rng.uniform(0, 2 * np.pi, shape)
    offset = np.concatenate([np.cos(angle), np.sin(angle)], -1)
    return (points[:, None] + radius * np.sqrt(rng.random(shape)) * offset).reshape(
        -1, points.shape[1], 2
    )


def fit(points, centers, shape, radius, seed, steps=400):
    # Compare each role to uniform background with a shared coordinate encoder.
    k = len(centers)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, k)
        )
        x = torch.tensor((points - centers) / radius, dtype=torch.float32)
        origin = torch.tensor(centers, dtype=torch.float32)
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(steps):
            batch = x[torch.randint(len(x), (64,))]
            negative = (
                torch.rand_like(batch) * torch.tensor(shape[::-1]) - origin
            ) / radius
            logits = net(torch.cat([batch, negative])).diagonal(dim1=1, dim2=2)
            a, b = logits.chunk(2)
            loss = (F.softplus(-a) + F.softplus(b)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    @torch.no_grad()
    def score(p, j):
        return net(torch.tensor((p - centers[j]) / radius, dtype=torch.float32))[
            ..., j
        ].numpy()

    return score


def footprints(train, held, centers, shape, radius, seed):
    rng = np.random.default_rng(seed)
    a = jitter(train, radius, rng, 16)
    b = jitter(held, radius, rng, 32)
    net = fit(a, centers, shape, radius, seed)
    y, x = np.mgrid[: shape[0] : 3, : shape[1] : 3]
    grid = np.stack([x, y], -1)
    out = {m: [] for m in ("learned", "ellipse", "box", "static")}
    for j, c in enumerate(centers):
        cov = np.linalg.inv(np.cov(a[:, j].T))

        def ellipse(p, c=c, cov=cov):
            return -(((p - c) @ cov) * (p - c)).sum(-1)

        def box(p, c=c, cov=cov):
            return -np.max(abs(p - c) / np.sqrt(np.diag(np.linalg.inv(cov))), axis=-1)

        for name, fn in [
            ("learned", lambda p, j=j: net(p, j)),
            ("ellipse", ellipse),
            ("box", box),
        ]:
            threshold = np.quantile(fn(b[:, j]), 0.05)
            field = fn(grid)
            pix = cv.remap(
                field.astype("f"),
                *np.indices(shape, dtype="f")[::-1] / 3,
                cv.INTER_LINEAR,
                borderMode=cv.BORDER_REPLICATE,
            )
            out[name].append(pix >= threshold)
        # Match the learned mask area with a disk to isolate shape from size.
        dist = ((np.indices(shape)[::-1].transpose(1, 2, 0) - c) ** 2).sum(-1)
        area = int(out["learned"][-1].sum())
        out["static"].append(
            dist <= np.partition(dist.ravel(), max(0, area - 1))[max(0, area - 1)]
        )
    return {m: np.stack(v) for m, v in out.items()}
