"""Learn the extent of a consistent reflection around a paired landmark."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .attachment_end import footprint, sample
from .paired_extent import adjust, aligned, lengths


def views(image, inventory, extent):
    points, scores = inventory.model.locate(image)
    if scores[1] < inventory.threshold:
        return []
    crops, grid = aligned(image, points[:2], inventory.radius)
    observed = lengths(extent.net, crops[None])[0]
    if not extent.accepts(observed):
        return []
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    offsets = np.arange(-40, 41) * inventory.radius / 20
    rows = []
    for frame in adjust(crops, grid, observed):
        center = frame[24, 5]
        axis = frame[24, 45] - center
        axis = axis / np.linalg.norm(axis)
        rows.append((sample(gray, center, axis, offsets, offsets), center, axis))
    return rows


def profiles(crops, size):
    # Undo the margin in footprint to measure the bright core.
    width, height = np.rint(np.array(size) * 15).astype(int)
    region = np.s_[
        40 - height // 2 - 4 : 41 + height // 2 + 4,
        40 - width // 2 - 7 : 41 + width // 2 + 7,
    ]
    return np.stack([cv.blur(x.astype("f"), (3, 3))[region].max(0) for x in crops])


def encode(x, width):
    peaks = x.topk(width, dim=1).values
    return (1 - peaks / peaks[:, :1].clamp(min=1)) * 10


def fit(data, width, seed, steps=300):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(width, 16), nn.SiLU(), nn.Linear(16, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.006)
    x = torch.from_numpy(data)
    for _ in range(steps):
        clean = x[torch.randint(len(x), (128,))]
        # Hide part of the reflection from either direction.
        fraction = 0.25 + 0.45 * torch.rand(len(clean), 1)
        edge = torch.linspace(0, 1, clean.shape[1])[None]
        hide = torch.where(torch.rand(len(clean), 1) < 0.5, edge, 1 - edge) < fraction
        damaged = clean * torch.where(
            hide, 0.35 + 0.45 * torch.rand(len(clean), 1), 1.0
        )
        logits = net(encode(torch.cat([clean, damaged]), width)).reshape(2, -1)
        loss = F.softplus(logits[0]).mean() + F.softplus(-logits[1]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


class PairedReflection:
    @classmethod
    def learn(cls, inventory, extent, train, validation, seed):
        self = cls()
        self.inventory = inventory
        self.extent = extent

        def collect(images):
            return [x for im in images for x, _, _ in views(im, inventory, extent)]

        normal = collect(train)
        if len(normal) < 32:
            return None
        self.size = footprint(normal)
        if self.size is None or min(self.size) < 0.5 or max(self.size) > 3:
            return None
        self.width = round(self.size[0] * 15)
        self.net = fit(profiles(normal, self.size), self.width, seed)
        checks = collect(validation)
        if len(checks) < 16:
            return None
        self.limit = float(self.scores(checks).max())
        return self

    @torch.no_grad()
    def scores(self, crops):
        x = torch.from_numpy(profiles(crops, self.size))
        return self.net(encode(x, self.width))[:, 0].numpy()

    def predict(self, image):
        rows = views(image, self.inventory, self.extent)
        if not rows:
            return None
        scores = self.scores([a for a, _, _ in rows])
        active = np.flatnonzero(scores > self.limit)
        if not len(active):
            return None
        mask = np.zeros(image.shape[:2], "uint8")
        for i in active:
            _, center, axis = rows[i]
            side = axis[::-1] * [1, -1]
            w, h = np.array(self.size) * self.inventory.radius / 2
            corners = [
                center + axis * x + side * y
                for x, y in [(-w, -h), (w, -h), (w, h), (-w, h)]
            ]
            cv.fillConvexPoly(mask, np.rint(corners).astype("int32"), 1)
        return mask > 0
