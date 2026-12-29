"""Learn spatial color changes from normal photos and synthetic chromatic shifts."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def features(im):
    x = []
    for k in (5, 13):
        b, g, r = cv.split(cv.blur(im, (k, k))[::3, ::3].astype("f"))
        x.extend([g / 128 - 1, (b - g) / 10, (r - g) / 10])
    y, u = np.indices(g.shape, dtype="f")
    return np.stack(x + [u / g.shape[1] * 2 - 1, y / g.shape[0] * 2 - 1], -1)


@torch.random.fork_rng(devices=[])
def train_model(images, seed):
    torch.manual_seed(seed)
    x = torch.from_numpy(
        np.concatenate([features(im).reshape(-1, 8)[::31] for im in images])
    )
    net = nn.Sequential(
        nn.Linear(8, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1)
    )
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(1250):
        a = x[torch.randint(len(x), (512,))]
        direction = nn.functional.normalize(torch.randn(len(a), 2))
        shift = direction * (0.6 + torch.rand(len(a), 1) ** 2 * 4)
        b = a.clone()
        b[:, 1:3] += shift
        b[:, 4:6] += shift * (0.5 + 0.5 * torch.rand(len(a), 1))
        loss = (
            nn.functional.softplus(net(a)).mean()
            + nn.functional.softplus(-net(b)).mean()
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return net.eval()


@torch.no_grad()
def score(net, im):
    z = net(torch.from_numpy(features(im))).numpy()[:, :, 0]
    return cv.blur(np.clip(z, -6, 10), (3, 3))


def evidence(net, im):
    b, g, r = cv.split(cv.blur(im, (7, 7))[::3, ::3].astype("f"))
    # A linear ramp across the three channels often comes from reflections.
    return score(net, im), abs(b + r - 2 * g)


def candidate(z, contrast):
    count, labels, stats, _ = cv.connectedComponentsWithStats(
        np.uint8((z > 5) & (contrast > 20))
    )
    if count < 2:
        return 0, None
    index = 1 + stats[1:, 4].argmax()
    return int(stats[index, 4]), labels == index


def fit(train, val, seed):
    net = train_model(train, seed)
    limit = max(candidate(*evidence(net, im))[0] for im in val)
    return net, max(3, 2 * limit), quiet_colors(train)


def quiet_colors(train):
    # Replacing an existing outline is risky if ordinary product colors
    # already span more than the strongest simulated change (46 levels).
    spread = np.concatenate([np.ptp(im[::12, ::12], axis=2).ravel() for im in train])
    return np.percentile(spread, 99) <= 46


def propose(model, im, previous_area):
    net, limit, quiet = model
    if previous_area and not quiet:
        return None
    z, contrast = evidence(net, im)
    return outline(z, contrast, limit, im.shape[:2], previous_area)


def outline(z, contrast, limit, shape, previous_area):
    size, core = candidate(z, contrast)
    if size <= limit:
        return None
    _, labels = cv.connectedComponents(np.uint8((z > 2) & (contrast > 6)))
    grown = labels == labels[core][0]
    # Avoid replacing a localized warning with a large weakly supported region.
    if previous_area and (
        size * 10 < grown.sum() or previous_area > 0.03 * np.prod(shape)
    ):
        return None
    h, w = shape
    return grown[
        np.minimum((np.arange(h) + 1) // 3, len(grown) - 1)[:, None],
        np.minimum((np.arange(w) + 1) // 3, grown.shape[1] - 1),
    ]
