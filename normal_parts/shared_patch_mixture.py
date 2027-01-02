"""Learn whether a center and its surroundings could share one healthy image."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

WINDOWS = (3, 9, 23)


def features(image):
    x = (
        cv.resize(image, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA).astype(
            "f"
        )
        / 64
        - 2
    )
    y, z = np.mgrid[: x.shape[0], : x.shape[1]].astype("f")
    parts = [x, np.stack([y / y.max() * 4 - 2, z / z.max() * 4 - 2], 2)]
    for k in WINDOWS:
        u = cv.blur(x, (k, k))
        parts.extend([u, np.sqrt(np.maximum(0, cv.blur(x * x, (k, k)) - u * u))])
    return np.concatenate(parts, 2)


def blend(ua, sa, ub, sb, w):
    """Mean and standard deviation of two populations with donor fraction w."""
    variance = (
        (1 - w) * sa.square() + w * sb.square() + w * (1 - w) * (ua - ub).square()
    )
    return ua * (1 - w) + ub * w, variance.sqrt()


def corrupt(a, mixture):
    b = a.roll(1, 0)
    c = a.clone()
    if not mixture:
        for rows, k in zip(
            torch.tensor_split(torch.arange(len(a)), 4), (3, 5, 11, 17), strict=True
        ):
            c[rows, :k] = b[rows, :k]
        return c
    r = torch.rand(len(a), 1) ** 2 * 10 + 0.4
    b[:, :3] += torch.randn(len(a), 3) * 0.35
    c[:, :3] = b[:, :3]
    for j, k in enumerate(WINDOWS):
        m = 5 + j * 6
        w = (r / k * 2).square().clip(max=1)
        ua, sa = a[:, m : m + 3], a[:, m + 3 : m + 6]
        ub, sb = b[:, m : m + 3] + (b[:, :3] - b[:, 5:8]) * 0.5, b[:, m + 3 : m + 6]
        c[:, m : m + 3], c[:, m + 3 : m + 6] = blend(ua, sa, ub, sb, w)
    return c


def network():
    return nn.Sequential(
        nn.Linear(23, 64),
        nn.SiLU(),
        nn.Linear(64, 64),
        nn.SiLU(),
        nn.Linear(64, 32),
        nn.SiLU(),
        nn.Linear(32, 1),
    )


def train(x, seed, mixture, steps=1200):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        sampler = torch.Generator().manual_seed(seed)
        net = network()
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(steps):
            a = x[torch.randint(len(x), (1024,), generator=sampler)]
            c = corrupt(a, mixture)
            pred = net(torch.cat([a, c])).view(2, -1)
            loss = (
                nn.functional.softplus(pred[0]).mean()
                + nn.functional.softplus(-pred[1]).mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@torch.no_grad()
def scores(nets, image):
    x = torch.from_numpy(features(image))
    return np.stack(
        [cv.GaussianBlur(net(x).numpy()[:, :, 0], (5, 5), 0.85) for net in nets]
    )
