"""Learn altered ends from the principal axes of recurring material components."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .site_axis_paths import PathDecoder
from .site_stable_mass import bins


def axes(image, mass):
    active = mass.weights[bins(image)] >= mass.threshold
    n, labels, stats, centers = cv.connectedComponentsWithStats(active.astype("B"))
    k = len(mass.typical)
    if n <= k:
        return None
    ids = np.argsort(-stats[1:, 4])[:k] + 1
    rows = []
    for j in ids:
        x, y, w, h, area = stats[j]
        yy, xx = np.where(labels[y : y + h, x : x + w] == j)
        xy = np.stack([xx + x, yy + y], 1) - centers[j]
        values, vectors = np.linalg.eigh((xy.T @ xy) / area)
        rows.append([*centers[j], *vectors[:, -1], np.sqrt(values[-1])])
    return np.array(rows)


def crops(image, poses, scale):
    y, x = np.mgrid[-14:15, -56:57]
    u = poses[:, 2:4] * scale
    grid = (
        poses[:, None, None, :2]
        + u[:, None, None] * x[..., None]
        + (u[:, ::-1] * [1, -1])[:, None, None] * y[..., None]
    )
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    return cv.remap(
        gray, grid.astype("f").reshape(-1, 113, 2), None, cv.INTER_LINEAR
    ).reshape(len(poses), 29, 113)


def sides(x):
    data = torch.from_numpy(x.reshape(-1, 1, 29, 113)).float() / 127.5 - 1
    return torch.cat([data[..., 56:], data.flip((2, 3))[..., 56:]])


def distort(a, *, segment):
    y, t = torch.meshgrid(
        torch.linspace(-1, 1, 29), torch.linspace(-1, 1, 57), indexing="ij"
    )
    pivot = torch.rand(len(a), 1, 1) * 0.65 - 0.3
    slope = (torch.rand(len(a), 1, 1) * 0.95 + 0.5) * torch.randn(len(a), 1, 1).sign()
    shift = (t - pivot).relu() * slope
    grid = torch.stack([t.expand_as(shift), y + shift], 3)
    warped = F.grid_sample(a, grid, padding_mode="reflection", align_corners=True)
    if not segment:
        return torch.cat([a, warped]), torch.arange(2 * len(a)).ge(len(a)).float()
    target = (((y + shift / 2).abs() <= 0.15 + shift.abs() / 2) & (t > pivot)).float()
    erase = torch.rand(len(a), 1, 1) < 0.4
    inside = (t > pivot) & (y.abs() < 0.3)
    changed = torch.where(
        (inside & erase)[:, None], a.roll(10, 2), torch.where(erase[:, None], a, warped)
    )
    target = torch.where(erase, ((t > pivot) & (y.abs() <= 0.15)).float(), target)
    return changed, target


def fit(data, seed, *, segment):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        width = 64 if segment else 32
        net = nn.Sequential(
            nn.Conv2d(1, 8, 5, 2, 2),
            nn.SiLU(),
            nn.Conv2d(8, 16, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(16, 24, 3, 2, 1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(24 * 4 * 8, width),
            nn.SiLU(),
            nn.Linear(width, 29 * 57 if segment else 1),
        )
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.003)
        if segment:
            strength = data[:, 0, 13:16, 26:49].mean((1, 2))
            data = data[strength > strength.quantile(0.6)]
            if not len(data):
                return None
        for _ in range(450 if segment else 500):
            a = data[torch.randint(len(data), (64,))]
            if torch.rand(()) > 0.5:
                a = a.flip(2)
            x, y = distort(a, segment=segment)
            loss = F.binary_cross_entropy_with_logits(net(x).view_as(y), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return net.eval()


@torch.no_grad()
def score(net, data):
    return (
        torch.cat([net(a) + net(a.flip(2)) for a in data.split(128)]).flatten().numpy()
    )


def project(shape, pose, scale, reverse, field):
    unit = pose[2:4] * scale * (-1 if reverse else 1)
    side = unit[::-1] * [1, -1]
    matrix = np.stack([unit, side, pose[:2] - 14 * side], 1)
    return cv.warpAffine(field, matrix, shape[::-1]) > 0.5


@dataclass
class AxisDamage:
    scale: float
    detector: nn.Module
    decoder: nn.Module
    limit: float

    @classmethod
    def learn(cls, mass, train, validation, seed, *, paths=False):
        examples = [(im, p) for im in train if (p := axes(im, mass)) is not None]
        if len(examples) < 0.9 * len(train) or not examples:
            return None
        scale = round(float(np.median([p[:, 4] for _, p in examples]))) / 14
        if not scale:
            return None
        data = sides(np.stack([crops(im, p, scale) for im, p in examples]))
        detector = fit(data, seed, segment=False)
        decoder = (
            PathDecoder.fit(data, seed) if paths else fit(data, seed, segment=True)
        )
        held = [
            crops(im, p, scale)
            for im in validation
            if (p := axes(im, mass)) is not None
        ]
        if not held or decoder is None:
            return None
        limit = float(score(detector, sides(np.stack(held))).max())
        return cls(scale, detector, decoder, max(0.0, limit) * 1.5)

    @torch.no_grad()
    def options(self, mass, image, prior):
        same = {"strip": prior, "axis": prior}
        if prior.any() or (poses := axes(image, mass)) is None:
            return same
        data = sides(crops(image, poses, self.scale))
        scores = score(self.detector, data)
        idx = int(scores.argmax())
        if scores[idx] <= self.limit:
            return same
        x = data[idx : idx + 1]
        a = self.decoder(x).view(29, 57).sigmoid()
        b = self.decoder(x.flip(2)).view(29, 57).flip(0).sigmoid()
        strip = np.zeros((29, 57), "f")
        strip[12:17, 22:] = 1
        reverse, j = divmod(idx, len(poses))
        return {
            key: project(prior.shape, poses[j], self.scale, reverse, field)
            for key, field in (("strip", strip), ("axis", ((a + b) / 2).numpy()))
        }
