"""Learn partial loss inside repeated cells from synthetic edits of healthy crops."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .shared_cells import tiles


def batch(crops):
    return torch.from_numpy(crops).permute(0, 3, 1, 2).float() / 255


def damage(x, background, threshold):
    n, _, h, _ = x.shape
    axis = torch.linspace(-1, 1, h)
    y, z = torch.meshgrid(axis, axis, indexing="ij")
    chroma = x.amax(1) - x.amin(1)
    weights = (chroma - threshold).relu()
    mass = weights.sum((1, 2), keepdim=True).clamp_min(0.01)
    dy = y - (weights * y).sum((1, 2), keepdim=True) / mass
    dx = z - (weights * z).sum((1, 2), keepdim=True) / mass
    angle = torch.rand(n, 1, 1) * 2 * torch.pi
    radius = (
        (weights * (dx.square() + dy.square()))
        .sum((1, 2), keepdim=True)
        .div(mass)
        .sqrt()
    )
    erase = (
        dy * angle.sin() + dx * angle.cos()
        > (torch.rand(n, 1, 1) * 1.3 - 0.35) * radius
    )
    erase[: n // 3] = False
    region = (chroma > threshold) & erase
    alpha = F.max_pool2d(region.float()[:, None], 3, 1, 1)
    altered = x * (1 - alpha) + background * alpha
    return altered, region


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(
            nn.Conv2d(3, 12, 3, 1, 1), nn.SiLU(), nn.Conv2d(12, 12, 3, 2, 1), nn.SiLU()
        )
        self.encoder = nn.Sequential(
            nn.Conv2d(12, 24, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(24, 32, 3, 2, 1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(512, 128),
            nn.SiLU(),
            nn.Linear(128, 8 * 8 * 12),
            nn.SiLU(),
            nn.Unflatten(1, (12, 8, 8)),
        )
        self.up = nn.Sequential(
            nn.Conv2d(24, 16, 3, 1, 1),
            nn.SiLU(),
            nn.Conv2d(16, 4, 1),
            nn.PixelShuffle(2),
        )

    def forward(self, x):
        z = self.local(x)
        context = F.interpolate(
            self.encoder(z), scale_factor=2, mode="bilinear", align_corners=False
        )
        return self.up(torch.cat((z, context), 1))[:, 0]


@torch.random.fork_rng(devices=[])
def fit(x, threshold, seed, steps=1100):
    torch.manual_seed(seed)
    bg = x.median(0).values
    model = Decoder()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    for step in range(steps):
        ids = torch.randint(len(x), (32,))
        edited, missing = damage(x[ids], bg, threshold)
        turns = int(torch.randint(4, ()))
        logits = model(edited.rot90(turns, (-1, -2)) + 0.01 * torch.randn_like(edited))
        target = missing.rot90(turns, (-1, -2)).float()
        loss = F.binary_cross_entropy_with_logits(
            logits, target, pos_weight=torch.tensor(10.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


def restore(image, cell, field):
    l, t, r, b = cell
    out = np.zeros(image.shape[:2], bool)
    out[2 * t + 4 : 2 * b - 4, 2 * l + 4 : 2 * r - 4] = (
        cv.resize(field, (2 * (r - l - 4), 2 * (b - t - 4))) > 0.5
    )
    return out


class BreakReview:
    def __init__(self, axes, train, valid, seed):
        self.axes = axes
        groups = [
            np.concatenate([tiles(im, axes)[0] for im in images])
            for images in (train, valid)
        ]
        self.threshold = (
            cv.threshold(np.ptp(groups[0], 3).reshape(-1, 1), 0, 255, cv.THRESH_OTSU)[0]
            / 255
        )
        x = batch(groups[0])
        self.mass = self.measure(x).median().item()
        self.net = fit(x, self.threshold, seed)
        ref = np.concatenate([self.predict(v) for v in batch(groups[1]).split(64)])
        self.limit = self.scores(ref).max(0)

    def measure(self, x):
        return ((x.amax(1) - x.amin(1)) > self.threshold).float().sum((1, 2))

    @torch.no_grad()
    def predict(self, x):
        return (
            torch.stack(
                [self.net(x.rot90(i, (-1, -2))).rot90(-i, (-1, -2)) for i in range(4)]
            )
            .mean(0)
            .sigmoid()
            .numpy()
        )

    def scores(self, fields):
        return np.stack(
            [fields.max((1, 2)), fields.sum((1, 2)), (fields > 0.5).sum((1, 2))], 1
        )

    def options(self, image):
        crops, cells = tiles(image, self.axes)
        x = batch(crops)
        mass = self.measure(x).numpy() / self.mass
        fields = self.predict(x)
        stats = self.scores(fields)
        out = {}
        for i, k in enumerate(("peak", "total", "area")):
            j = stats[:, i].argmax()
            if stats[j, i] > self.limit[i] and mass[j] > 0.1:
                for t in (0.25, 0.5, 0.75):
                    mask = restore(image, cells[j], fields[j] * (0.5 / t))
                    if mask.any():
                        out[k + str(int(t * 100))] = mask
        return out
