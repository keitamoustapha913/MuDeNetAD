"""Recover a weak landmark by training with its central evidence removed."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .area_landmarks import thumbnail


def features(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")
    thumb = thumbnail(image)
    size = thumb.shape[1::-1]
    texture = cv.resize(
        abs(gray - cv.blur(gray, (5, 5))), size, interpolation=cv.INTER_AREA
    )
    return np.dstack((thumb.mean(2), np.minimum(texture / 32, 1))).astype("f")


def network():
    layers = []
    channels = 2
    for dilation in (1, 1, 2, 4, 4, 2, 1):
        layers.extend(
            (
                nn.Conv2d(
                    channels, 12, 3, padding=dilation, dilation=dilation, bias=False
                ),
                nn.BatchNorm2d(12),
                nn.SiLU(),
            )
        )
        channels = 12
    return nn.Sequential(*layers, nn.Conv2d(12, 1, 1)).to(
        memory_format=torch.channels_last
    )


def train_net(images, points, radius, seed, *, erase=True, steps=550):
    torch.manual_seed(seed)
    net = network()
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    x = torch.from_numpy(images).permute(0, 3, 1, 2)
    y, u = torch.meshgrid(
        torch.arange(x.shape[-2]), torch.arange(x.shape[-1]), indexing="ij"
    )
    a, b = (
        torch.tensor(points, dtype=torch.float32)
        .transpose(0, 2)
        .transpose(1, 2)[..., None, None]
    )
    distance = ((u - a) ** 2 + (y - b) ** 2).sqrt() / radius
    target = torch.exp(-0.5 * (distance.amin(1) / 0.4) ** 2)
    for step in range(steps):
        ids = torch.randint(len(x), (8,))
        batch = x[ids]
        truth = target[ids]
        if erase:
            # One randomly selected landmark loses central evidence. Also erase
            # random background patches so the shape of the edit is uninformative.
            delta = distance[ids, torch.randint(points.shape[1], (8,))]
            other = (
                (u - torch.rand(8, 1, 1) * x.shape[-1]) ** 2
                + (y - torch.rand(8, 1, 1) * x.shape[-2]) ** 2
            ).sqrt() / radius
            d = torch.minimum(delta, other)
            alpha = ((torch.rand(8, 1, 1) * 0.65 + 0.75 - d) * 3).clamp(0, 1)
            alpha[::3] = 0
            fill = (
                torch.rand(8, 2, 1, 1) * torch.tensor([0.55, 0.09])[None, :, None, None]
            )
            batch = batch + (fill - batch) * alpha[:, None]
        if step % 2:
            batch, truth = batch.flip(3), truth.flip(2)
        if step % 4 < 2:
            batch, truth = batch.flip(2), truth.flip(1)
        if step == steps * 4 // 5:
            opt.param_groups[0]["lr"] = 0.0008
        logits = net(batch * 2 - 1)[:, 0]
        loss = F.binary_cross_entropy_with_logits(
            logits, truth, pos_weight=torch.tensor(5.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def best(field, positions, radius):
    y, x = np.indices(field.shape)
    keep = np.ones(field.shape, bool)
    for u, v in positions:
        keep &= (x - u) ** 2 + (y - v) ** 2 > (1.5 * radius) ** 2
    scores = np.where(keep, field, -np.inf)
    v, u = np.unravel_index(scores.argmax(), scores.shape)
    return float(scores[v, u]), np.array([u, v])


@dataclass
class HiddenAnchor:
    net: nn.Module
    radius: float
    scale: np.ndarray
    low: float
    high: float

    @torch.no_grad()
    def field(self, image):
        x = torch.from_numpy(features(image)).permute(2, 0, 1)[None]
        return self.net(x * 2 - 1)[0, 0].numpy()

    @classmethod
    def learn(cls, train, val, train_rows, val_rows, radius, seed, *, erase=True):
        x = np.stack([features(im) for im in train])
        scale = np.array(train.shape[1:3][::-1]) / np.array(x.shape[1:3][::-1])
        centers = train_rows[:, :-1, :2] / scale - 0.5
        with torch.random.fork_rng(devices=[]):
            net = train_net(x, centers, radius, seed, erase=erase)
        model = cls(net, radius, scale, -np.inf, np.inf)
        for im, row in zip(val, val_rows, strict=True):
            field = model.field(im)
            points = row[:-1, :2] / scale - 0.5
            model.low = max(model.low, best(field, points, radius)[0])
            model.high = min(model.high, best(field, points[:-1], radius)[0])
        return model

    def inspect(self, image, row):
        field = self.field(image)
        score, point = best(field, row[:-2, :2] / self.scale - 0.5, self.radius)
        center = (point + 0.5) * self.scale
        y, x = np.ogrid[: image.shape[0], : image.shape[1]]
        footprint = ((x - center[0]) / self.scale[0]) ** 2 + (
            (y - center[1]) / self.scale[1]
        ) ** 2 <= self.radius**2
        return score, footprint
