"""Learn directional evidence and complementary identities around normal landmarks."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def sample(image, points, radius, angles=72):
    theta = np.arange(angles) * 2 * np.pi / angles
    axes = np.stack([np.cos(theta), np.sin(theta)], -1)
    sides = axes[:, ::-1] * [1, -1]
    along = np.linspace(0, 10, 40)
    across = np.linspace(-1, 1, 7)
    offsets = (
        axes[:, None, None] * along[None, None, :, None]
        + sides[:, None, None] * across[None, :, None, None]
    ) * radius
    grid = points[:, None, None, None, :2] + offsets
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    coords = grid.reshape(-1, grid.shape[-2], 2).astype("f")
    return cv.remap(
        gray, coords, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
    ).reshape(grid.shape[:-1])


def prepare(samples):
    x = torch.as_tensor(samples, dtype=torch.float32)
    contrast = x - x.mean(3, keepdim=True)
    return contrast[:, :, :, 3] / contrast.std((2, 3, 4), keepdim=True).clamp_min(
        5
    ).squeeze(-2)


class RayInventory(nn.Module):
    def __init__(self):
        super().__init__()
        self.direction = nn.Parameter(torch.zeros(40))
        self.identity = nn.Sequential(
            nn.Linear(10, 12), nn.SiLU(), nn.Linear(12, 1), nn.Tanh()
        )

    def forward(self, x):
        weights = (x @ self.direction.softmax(0) * 12).softmax(-1)
        aligned = (weights[..., None] * x).sum(2)
        features = aligned.unflatten(-1, (10, 4)).mean(-1)
        return self.identity(features).squeeze(-1), weights

    @classmethod
    def fit(cls, x, seed, *, shuffled=False, fixed=False, steps=400):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = cls()
            net.direction.requires_grad_(not fixed)
            opt = torch.optim.AdamW(net.parameters(), lr=0.01)
            for i in range(steps):
                batch = x[torch.randint(len(x), (24,))]
                order = torch.randperm(batch.size(0) * batch.size(1))
                if shuffled:
                    batch = batch.flatten(0, 1)[order].reshape_as(batch)
                values, _ = net(batch)
                loss = (
                    values.sum(1).square().mean() / values.size(1)
                    + (values.std() - 1).square()
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        return net.eval()

    @torch.no_grad()
    def measure(self, x):
        values, weights = self(x)
        return values.numpy(), weights.argmax(-1).numpy()


def difference_band(profiles, values):
    """Find the contiguous distances that distinguish the two learned roles."""
    labels = values > 0
    if labels.all() or not labels.any():
        return None
    diff = np.abs(
        np.median(profiles[labels], axis=0) - np.median(profiles[~labels], axis=0)
    )
    smooth = np.convolve(diff, [0.25, 0.5, 0.25], mode="same")
    peak = smooth.argmax()
    if smooth[peak] <= 0:
        return None
    selected = smooth > smooth[peak] * 0.5
    a = b = peak
    while a > 0 and selected[a - 1]:
        a -= 1
    while b + 1 < len(diff) and selected[b + 1]:
        b += 1
    return [int(a), int(b + 1)]


def project(shape, points, angles, active, radius, band, bins):
    mask = np.zeros(shape, "uint8")
    if band is None:
        return mask.astype(bool)
    for point, angle, keep in zip(points, angles, active, strict=True):
        if not keep:
            continue
        theta = 2 * np.pi * angle / bins
        axis = np.array([np.cos(theta), np.sin(theta)])
        ends = point[:2] + (np.array(band)[:, None] - 0.5) * axis * radius * 10 / 39
        edge = axis[::-1] * [1, -1] * radius * 0.5
        corners = np.concatenate([ends + edge, ends[::-1] - edge])
        cv.fillConvexPoly(mask, np.rint(corners).astype("i"), 1)
    return mask.astype(bool)


def inspect(net, train, val, test, points, shape, radius):
    own, ori = net.measure(train)
    held, _ = net.measure(val)
    profiles = train.numpy()[
        np.arange(len(train))[:, None], np.arange(train.size(1)), ori
    ]
    band = difference_band(profiles, own)
    target = int(np.bincount((own > 0).sum(1)).argmax())
    fraction = float(((held > 0).sum(1) == target).mean())
    result = {
        "band": band,
        "target": target,
        "agreement": fraction,
        "spread": float(held.sum(1).std() / max(held.std(), 1e-6)),
        "weights": net.direction.softmax(0).detach().tolist(),
    }
    observed, angles = net.measure(test)

    def predict(i):
        labels = observed[i] > 0
        count = int(labels.sum())
        active = (
            labels
            if count > target
            else (~labels if count < target else np.zeros_like(labels))
        )
        return count, project(
            shape, points[i], angles[i], active, radius, band, test.size(2)
        )

    return result, predict
