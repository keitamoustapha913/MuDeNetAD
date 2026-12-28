"""Learn the extent of displaced material along an aligned extension."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def practice(ends, ref, seed, n=2400, *, smooth=False):
    rng = np.random.default_rng(seed)
    axis, radius = ref
    # Training uses two straight segments. Validation uses a smooth arc.
    x = np.arange(32, dtype="f")[None, :]
    start = rng.uniform(0, 16, (n, 1))
    t = np.clip((x - start) / (32 - start), 0, 1)
    h = rng.uniform(2, 6, (n, 1)) * rng.choice([-1, 1], (n, 1))
    turn = rng.uniform(0.25, 0.8, (n, 1))
    shift = h * (
        np.minimum(t / turn, 1)
        - np.maximum((t - turn) / (1 - turn), 0) * rng.uniform(0.5, 1.8, (n, 1))
    )
    if smooth:
        shift = h * np.sin(t * np.pi)
    y = np.arange(16, dtype="f")[:, None]
    samples = [
        cv.remap(
            p, np.broadcast_to(x + 8, (16, 32)), y + 16 - d.astype("f"), cv.INTER_LINEAR
        )
        for p, d in zip(ends[rng.integers(len(ends), size=n)], shift, strict=True)
    ]
    # Label the space swept by the healthy profile only after the bend begins.
    low = axis + np.minimum(shift, 0) - radius
    high = axis + np.maximum(shift, 0) + radius
    target = (y >= low[:, None]) & (y <= high[:, None]) & (x >= start[:, None])
    return np.stack(samples), target


def inputs(samples):
    # Each column supplies a vertical brightness profile and its centered copy.
    t = torch.from_numpy(np.stack(samples)).float() / 128
    return torch.cat([t, t - t.mean(1, keepdim=True)], 1)


def fit(ends, ref, seed, steps=250):
    images, masks = practice(ends, ref, seed)
    x = inputs(images)
    y = torch.from_numpy(masks).float()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Conv1d(32, 32, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(32, 32, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(32, 16, 5, padding=2),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(steps):
            idx = torch.randint(len(x), (64,))
            z = net(x[idx])
            loss = nn.functional.binary_cross_entropy_with_logits(z, y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def predict(net, samples):
    return net(inputs(samples)).sigmoid().numpy()


def outline(net, patch):
    mask = np.zeros((48, 48), "f")
    mask[16:32, 8:40] = predict(net, [patch[16:32, 8:40]])[0]
    return mask
