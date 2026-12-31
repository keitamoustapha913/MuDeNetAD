"""Learn narrow, straight intrusions in rapidly varying material."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import material_regions as regions


def discover(train):
    features = np.stack([regions.features(regions.thumbnail(im)) for im in train])
    labels = regions.discover(features)
    if labels is None:
        return None
    h, w = train[0].shape[:2]
    labels = cv.resize(labels.astype("B"), (w, h), interpolation=cv.INTER_NEAREST)
    # Choose the material with the strongest short-range texture.
    gradient = np.mean([cv.absdiff(im[:, 1:], im[:, :-1]) for im in train[::8]], axis=0)
    strengths = []
    for k in range(1, int(labels.max()) + 1):
        m = (labels[:, 1:] == k) & (labels[:, :-1] == k)
        if m.any():
            for channel, value in enumerate(gradient[m].mean(0)):
                strengths.append((value, k, channel))
    if not strengths:
        return None
    _, k, channel = max(strengths)
    return labels == k, channel


ANGLES = np.arange(72) * np.pi / 72
COS = np.cos(ANGLES)
SIN = np.sin(ANGLES)


def candidate(im, area, channel):
    z = im[:, :, channel].copy()
    low, high = np.percentile(z[area], [12, 20])
    y, x = np.where((z < low) & area)
    if not len(y):
        return None
    z[~area] = 255
    z = np.pad(z, 30, constant_values=255)
    index = (y + 30) * z.shape[1] + x + 30

    def shift(t):
        return np.rint(SIN * t).astype(int) * z.shape[1] + np.rint(COS * t).astype(int)

    flat = z.ravel()
    gate = flat[index[:, None] + shift(-24)] < high
    for d in (24, -12, 12):
        gate &= flat[index[:, None] + shift(d)] < high
    i, j = np.where(gate)
    if not len(i):
        return None
    offsets = shift(np.arange(-24, 25, 2)[:, None]).T
    pos = index[i, None] + offsets[j]
    center = flat[pos].astype("f")
    z.fill(0)
    z[30:-30, 30:-30] = np.where(area, im[:, :, channel], 0)
    side = (np.rint(COS * 5).astype(int) * z.shape[1] - np.rint(SIN * 5).astype(int))[
        j, None
    ]
    contrast = np.minimum(flat[pos + side], flat[pos - side]) - center
    scores = contrast.mean(1) / (8 + center.std(1))
    best = scores.argmax()
    return float(scores[best]), (
        int(x[i[best]]),
        int(y[i[best]]),
        float(ANGLES[j[best]]),
    )


def grid(frame):
    x, y, a = frame
    u, v = np.mgrid[-40:41, -10:11]
    return np.float32(
        np.stack(
            [x + u * np.cos(a) - v * np.sin(a), y + u * np.sin(a) + v * np.cos(a)], 2
        )
    )


def sample(im, frame):
    return cv.remap(
        im, grid(frame), None, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT_101
    )


@torch.random.fork_rng(devices=[])
def train_net(train, area, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    points = np.argwhere(area)
    views = []
    for im in train:
        for y, x in points[rng.integers(len(points), size=3)]:
            views.append(sample(im, (x, y, rng.uniform(0, np.pi))))
    inputs = torch.from_numpy(np.stack(views)).float().permute(0, 3, 1, 2) / 255
    net = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.SiLU(),
        *[
            layer
            for d in (1, 2, 4, 2)
            for layer in (
                nn.Conv2d(8, 8, 3, padding=(d, 1), dilation=(d, 1)),
                nn.BatchNorm2d(8),
                nn.SiLU(),
            )
        ],
        nn.Conv2d(8, 1, 1),
    ).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    n = 16

    def rand():
        return torch.rand(n, 1, 1)

    for step in range(400):
        if step == 320:
            opt.param_groups[0]["lr"] = 0.0008
        images = inputs[torch.randint(len(inputs), (n,))]
        u = torch.arange(-40, 41)[None, :, None] + (rand() - 0.5) * 16
        v = (
            torch.arange(-10, 11)[None, None, :]
            + (rand() - 0.5) * 3
            + (rand() - 0.5) * 0.09 * u
        )
        mask = (
            ((abs(u) - (16 + rand() * 19)).clip(0) ** 2 + v**2)
            < (1.3 + rand() * 2.2) ** 2
        ).float() * (rand() > 0.2)
        alpha = nn.functional.avg_pool2d(mask, 3, 1, 1, count_include_pad=False)
        # Sample a dark tone from this material and add mild surface variation.
        palette = images.flatten(2)
        idx = palette.mean(1).argsort(1)[:, :100]
        color = palette.gather(2, idx[:, None].expand(-1, 3, -1)).mean(2)[
            :, :, None, None
        ]
        paint = color * (0.65 + 0.9 * rand()[:, None]) + 0.025 * torch.randn_like(
            images
        )
        edited = images + (paint - images) * alpha[:, None]
        pred = net(edited.contiguous(memory_format=torch.channels_last))[:, 0]
        loss = nn.functional.binary_cross_entropy_with_logits(pred, mask)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def segment(net, im, frame):
    patch = sample(im, frame)
    x = torch.from_numpy(patch).float().permute(2, 0, 1)[None] / 255
    pred = net(x)[0, 0].numpy()
    _, labels = cv.connectedComponents((pred > 0).astype("B"))
    k = labels[40, 10]
    if not k:
        return None
    x0, y0, angle = frame
    c, s = np.cos(angle), np.sin(angle)
    mapping = np.float32([[-s, c, x0 + 10 * s - 40 * c], [c, s, y0 - 10 * c - 40 * s]])
    return (
        cv.warpAffine(
            (labels == k).astype("B"), mapping, im.shape[1::-1], flags=cv.INTER_NEAREST
        )
        > 0
    )


@dataclass
class Insert:
    area: np.ndarray
    channel: int
    limit: float
    net: nn.Module

    @classmethod
    def fit(cls, train, valid, seed):
        if min(len(train), len(valid)) < 5:
            return None
        found = discover(train)
        if found is None:
            return None
        area, channel = found
        scores = [
            candidate(im, area, channel) for group in (train, valid) for im in group
        ]
        if any(s is None for s in scores):
            return None
        return cls(
            area, channel, max(s[0] for s in scores), train_net(train, area, seed)
        )

    def propose(self, im):
        hit = candidate(im, self.area, self.channel)
        if hit is None or hit[0] <= self.limit:
            return None
        return segment(self.net, im, hit[1])

    def fill(self, im, prior):
        if prior.any():
            return prior
        mask = self.propose(im)
        return prior if mask is None else mask
