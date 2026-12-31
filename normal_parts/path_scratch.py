"""Learn narrow surface losses relative to a path's own color and cross-section."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import path_palette as paths


def fields(patch):
    r = patch.shape[1] // 2
    color = np.median(patch[:, r - 1 : r + 2].astype("f"), axis=(0, 1))
    direction = color - color.mean()
    energy = direction @ direction
    if energy <= 0:
        return None
    projection = (patch @ direction) / energy
    loss = np.median(projection, axis=0) - projection
    return np.stack([loss, loss - np.median(loss, axis=1, keepdims=True)], 0)


@torch.no_grad()
def peak(values, network=None):
    width = values.shape[-1]
    margin = width * 2
    if values.shape[1] <= 2 * margin:
        return None
    radius = width // 4
    response = (
        values[1]
        if network is None
        else network(torch.from_numpy(values[None]))[0, 0].numpy()
    )
    local = cv.blur(response, (1, 2 * radius + 1))
    core = local[margin:-margin, radius : width - radius]
    y, x = np.unravel_index(core.argmax(), core.shape)
    return float(core[y, x]), (int(y + margin), int(x + radius))


def corrupt(x):
    n, _, h, w = x.shape

    def rand():
        return torch.rand(n, 1, 1)

    along = torch.arange(h)[None, :, None] - rand() * h
    across = torch.arange(w)[None, None, :] - rand() * w + along * (rand() - 0.5) * 0.5
    distance = (along / (3 + rand() * 12)) ** 2 + (across / (0.7 + rand() * 1.8)) ** 2
    mask = (distance < 1).float() * (rand() > 0.25)
    blur = nn.functional.avg_pool2d(mask, 3, 1, 1, count_include_pad=False)
    loss = x[:, 0] + (0.2 + rand() * 0.9) * (0.5 * mask + 0.5 * blur)
    return torch.stack([loss, loss - loss.median(2, keepdim=True).values], 1), mask


@torch.random.fork_rng(devices=[])
def train(samples, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(2, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 1, 3, padding=1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.006)
    rng = np.random.default_rng(seed)
    for _ in range(400):
        batch = []
        for i in rng.integers(len(samples), size=24):
            start = rng.integers(samples[i].shape[1] - 47)
            batch.append(samples[i][:, start : start + 48])
        x, mask = corrupt(torch.tensor(np.stack(batch)))
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(x)[:, 0], mask, pos_weight=torch.tensor(3.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def outline(net, values, point):
    score = net(torch.from_numpy(values[None]))[0, 0].numpy()
    _, labels = cv.connectedComponents((score > 0).astype("B"))
    k = labels[point]
    return labels == k if k else None


def project(active, track, shape):
    """Cover both pixel rows contributing to a fractional remap sample."""
    x, y, _ = track
    along, across = np.where(active)
    rows = y[along] + across - active.shape[1] // 2
    mask = np.zeros(shape, bool)
    for yy in (np.floor(rows), np.ceil(rows)):
        valid = (yy >= 0) & (yy < shape[0])
        mask[yy[valid].astype(int), x[along[valid]]] = True
    return mask


def samples(data, group, radius):
    return [
        fields(paths.surface.sample(image, track, radius))
        for image, track in zip(data[1][group], data[3][group], strict=True)
    ]


@dataclass
class Scratch:
    turns: int
    prior: np.ndarray
    radius: int
    limit: float
    net: nn.Module
    context: nn.Module | None = None

    @classmethod
    def fit(cls, data, seed, *, learned=True):
        if data is None:
            return None
        radius = round(0.4 * float(np.median([t[2] for t in data[3]["train"]])))
        if radius < 2:
            return None
        normal, valid = [samples(data, k, radius) for k in ("train", "validation")]
        if (
            not normal
            or not valid
            or any(
                v is None or v.shape[1] < 48 or peak(v) is None for v in normal + valid
            )
        ):
            return None
        context = train_context(seed, normal) if learned else None
        limit = max(peak(v, context)[0] for v in normal + valid)
        return cls(data[0], data[2], radius, limit, train(normal, seed), context)

    def propose(self, image):
        view = np.rot90(image, self.turns)
        track = paths.discover(paths.student.crop(view), self.prior)
        if track is None:
            return None
        values = fields(paths.surface.sample(view, track, self.radius))
        if values is None:
            return None
        result = peak(values, self.context)
        if result is None or result[0] <= self.limit:
            return None
        active = outline(self.net, values, result[1])
        if active is None:
            return None
        return np.rot90(project(active, track, view.shape[:2]), -self.turns)

    def fill(self, image, prior):
        if prior.any():
            return prior
        mask = self.propose(image)
        return prior if mask is None else mask


@torch.random.fork_rng(devices=[])
def train_context(seed, trainvals, steps=600):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(2, 12, 3, padding=1),
        nn.BatchNorm2d(12),
        nn.SiLU(),
        nn.Conv2d(12, 16, 3, padding=(2, 1), dilation=(2, 1)),
        nn.BatchNorm2d(16),
        nn.SiLU(),
        nn.Conv2d(16, 16, 3, padding=(4, 1), dilation=(4, 1)),
        nn.BatchNorm2d(16),
        nn.SiLU(),
        nn.Conv2d(16, 12, 3, padding=(2, 1), dilation=(2, 1)),
        nn.SiLU(),
        nn.Conv2d(12, 1, 1),
    )
    net = net.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    rng = np.random.default_rng(seed)
    for step in range(steps):
        if step == steps * 4 // 5:
            opt.param_groups[0]["lr"] = 0.0008
        batch = []
        for i in rng.integers(len(trainvals), size=32):
            start = rng.integers(trainvals[i].shape[1] - 47)
            batch.append(trainvals[i][:, start : start + 48])
        x, mask = corrupt(torch.tensor(np.stack(batch)))
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(x)[:, 0], mask, pos_weight=torch.tensor(3.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()
