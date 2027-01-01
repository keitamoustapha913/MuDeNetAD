"""Learn scale violations directly from pasted, enlarged normal motifs."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from context_density import project
from normal_parts.mobile_parts import gray_grid
from normal_parts.patch_search import PatchSearch


def prepare(images, search=None):
    if search is None:
        search = PatchSearch.learn(images)
    if search is None:
        return None
    radius = round(2.4 * search.outer)
    tiles = []
    views = []
    for im in images:
        view = gray_grid(im)
        views.append(view)
        for x, y, _ in search.locate(im)[:-1]:
            pt = (
                x * view.shape[1] / im.shape[1] - 0.5,
                y * view.shape[0] / im.shape[0] - 0.5,
            )
            tiles.append(cv.getRectSubPix(view, (2 * radius + 1,) * 2, pt))
    tiles = np.stack(tiles)
    avg = np.median(tiles, axis=0)
    border = np.concatenate((avg[[0, -1]].flatten(), avg[:, [0, -1]].flatten()))
    contrast = abs(avg - np.median(border))
    _, mask = cv.threshold(contrast.astype("uint8"), 0, 1, cv.THRESH_OTSU)
    if mask.sum() < 4:
        return None
    return np.stack(views), tiles, mask


def batch(data, rng, n=12, size=64, zoom=True, lighting=None):
    views, tiles, mask = data
    h, w = views.shape[1:]
    images = np.empty((n, size, size), "f")
    labels = np.zeros_like(images)
    for i in range(n):
        y, x = rng.integers([h - size + 1, w - size + 1])
        im = views[rng.integers(len(views)), y : y + size, x : x + size].copy()
        if i < n // 2:
            tile = tiles[rng.integers(len(tiles))]
            factor = rng.uniform(1.55, 3.0) if zoom else 1.0
            transform = cv.getRotationMatrix2D(
                ((len(mask) - 1) / 2,) * 2, rng.uniform(0, 360), factor
            )
            transform[:, 2] += (size - len(mask)) / 2 + rng.uniform(-10, 10, 2)
            alpha = cv.warpAffine(mask.astype("f"), transform, (size, size))
            patch = cv.warpAffine(tile, transform, (size, size))
            patch = (
                (patch - patch.mean()) * rng.uniform(0.4, 1.15)
                + patch.mean()
                + rng.uniform(-50, 25)
            )
            if lighting is not None:
                # Match the local scene brightness while varying contrast and shading.
                level = lighting.uniform(0.25, 1.25)
                direction = lighting.uniform(0, 2 * np.pi)
                v, u = np.mgrid[-1 : 1 : complex(size), -1 : 1 : complex(size)]
                shade = lighting.uniform(0, 60) * (
                    u * np.cos(direction) + v * np.sin(direction)
                )
                patch = im.mean() + (patch - im.mean()) * level + shade
            labels[i] = alpha > 0.5
            alpha = cv.GaussianBlur(alpha, (5, 5), rng.uniform(0.3, 1.2))
            im = im * (1 - alpha) + patch.clip(0, 255) * alpha
        images[i] = im
    return torch.from_numpy(images[:, None]) / 127.5 - 1, torch.from_numpy(
        labels[:, None]
    )


class ZoomNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.SiLU())
        self.context = nn.Sequential(
            nn.AvgPool2d(2),
            nn.Conv2d(8, 12, 3, padding=1),
            nn.SiLU(),
            nn.AvgPool2d(2),
            nn.Conv2d(12, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv2d(16, 12, 3, padding=3, dilation=3),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Conv2d(20, 8, 3, padding=1), nn.SiLU(), nn.Conv2d(8, 1, 1)
        )

    def forward(self, x):
        a = self.local(x)
        b = F.interpolate(
            self.context(a), size=x.shape[-2:], mode="bilinear", align_corners=False
        )
        return self.head(torch.cat((a, b), 1))


@torch.random.fork_rng(devices=[])
def fit(data, seed, zoom=True, steps=400, observer=None, relight=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    lighting = np.random.default_rng(seed + 10000) if relight else None
    model = ZoomNet()
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    for step in range(1, steps + 1):
        x, y = batch(data, rng, zoom=zoom, lighting=lighting)
        z = model(x)
        prob = z.sigmoid()
        loss = F.binary_cross_entropy_with_logits(z, y) - 2 * (prob * y).sum() / (
            prob.sum() + y.sum() + 1
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if observer is not None:
            observer(model, step)
    return model.eval()


@torch.no_grad()
def proposal(model, image):
    x = torch.from_numpy(gray_grid(image))[None, None] / 127.5 - 1
    field = model(x)[0, 0].numpy()
    count, labels = cv.connectedComponents((field > 0).astype("uint8"))
    mass = np.bincount(labels.flatten(), field.clip(0).flatten(), minlength=count)
    best = int(mass.argmax())
    return float(mass[best]), project((labels == best) & (labels > 0), image.shape[:2])
