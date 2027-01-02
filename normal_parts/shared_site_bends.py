"""Learn partial loss and bending around an automatically discovered exterior."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .shared_site_tip import distort


def windows(region):
    """Sample both ends, starting next to the colored body."""
    side = len(region)
    _, x = np.where(region)
    x = x[x >= side // 2]
    first = int(x.min())
    width = side - first
    radius = min(side // 2 - 1, width // 2)
    if width <= 7:
        raise ValueError("Insufficient exterior extent")
    return slice(side // 2 - radius, side // 2 + radius + 1), slice(first, side)


def patches(image, items, region):
    rows, cols = windows(region)
    side = len(region)
    result = []
    for _, _, matrix in items:
        crop = cv.warpAffine(
            image,
            matrix,
            (side, side),
            flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
            borderMode=cv.BORDER_REFLECT,
        )
        result.append([crop[rows, cols], crop[::-1, ::-1][rows, cols]])
    return np.asarray(result)


def channels(p):
    z = p.astype("f")
    return np.stack([z.mean(-1), np.ptp(z, axis=-1)], axis=-3)


def scale(bank):
    z = channels(bank)
    h = z.shape[-2]
    center = z[..., h // 2 - 2 : h // 2 + 3, :]
    lo = np.median(z, axis=(0, 1, 3, 4))
    hi = np.percentile(center, 90, axis=(0, 1, 3, 4))
    return lo.astype("f"), (hi - lo).clip(min=1).astype("f")


def features(p, limits, gray=False):
    low, span = limits
    z = ((channels(p) - low[:, None, None]) / span[:, None, None]).clip(0, 1)
    if gray:
        z[:, :, 1] = z[:, :, 0]
    return torch.from_numpy(z)


def strength(x):
    middle = x.shape[-2] // 2
    signal = x.amin(2)
    return signal[:, :, middle - 3 : middle + 4].amax(2).mean(-1)


@torch.random.fork_rng(devices=[])
def train(x, seed, steps=500):
    torch.manual_seed(seed)
    n, _, _, h, w = x.shape
    strong = x[torch.arange(n), strength(x).argmax(1)]
    net = nn.Sequential(
        nn.Flatten(),
        nn.Linear(2 * h * w, 96),
        nn.SiLU(),
        nn.Linear(96, 64),
        nn.SiLU(),
        nn.Linear(64, h * w + 3),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for _ in range(steps):
        sample, label, mask = distort(strong[torch.randint(n, (64,))])
        logits = net(sample)
        loss = F.cross_entropy(
            logits[:, :3], label
        ) + F.binary_cross_entropy_with_logits(
            logits[:, 3:], mask.flatten(1).float(), pos_weight=torch.tensor(5.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def predictions(x, net):
    n, _, _, h, w = x.shape
    response = strength(x)
    idx = response.argmax(1)
    output = net(x[torch.arange(n), idx])
    confidence = output[:, 1:3].amax(1) - output[:, 0]
    reverse = net(x[torch.arange(n), 1 - idx])
    other = reverse[:, 1:3].amax(1) - reverse[:, 0]
    mask = output[:, 3:].reshape(n, h, w) > 0
    return (
        idx.numpy(),
        mask.numpy(),
        {
            "weak": -response.amax(1).numpy(),
            "network": confidence.numpy(),
            "both": torch.minimum(confidence, other).numpy(),
        },
    )


def restore(mask, flip, region, matrix, shape):
    out = np.zeros(region.shape, "B")
    out[windows(region)] = mask
    if flip:
        out = out[::-1, ::-1].copy()
    return cv.warpAffine(out, matrix, shape[::-1], flags=cv.INTER_NEAREST) > 0
