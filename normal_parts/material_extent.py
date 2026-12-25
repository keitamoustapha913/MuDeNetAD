"""Learn the footprint of a material and detect contraction or displacement."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def features(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")
    bands = np.dstack(
        [
            image.astype("f"),
            abs(gray - cv.blur(gray, (3, 3))),
            abs(gray - cv.blur(gray, (7, 7))),
        ]
    )
    layers = []
    for width in (5, 13, 25):
        kernel = (width, width)
        mean = cv.blur(bands, kernel)[::4, ::4]
        variance = cv.blur(bands**2, kernel)[::4, ::4] - mean * mean
        layers.extend([mean, np.sqrt(variance.clip(0))])
    return np.dstack(layers)


def distance(mask):
    return cv.distanceTransform(np.uint8(mask), cv.DIST_L2, 5)


def train(images, part, seed, *, steps=500, narrow=False):
    """Use reliable interior and exterior pixels as provisional class labels."""
    outside = distance(~part)[::4, ::4]
    sites = [
        np.argwhere((outside > 8) & (outside < 48 if narrow else True)),
        np.argwhere(distance(part)[::4, ::4] > 16),
    ]
    if any(not len(row) for row in sites):
        return None
    rng = np.random.default_rng(seed)
    data = []
    for image in images:
        x = features(image)
        data.append(
            np.stack(
                [x[tuple(row[rng.integers(len(row), size=384)].T)] for row in sites]
            )
        )
    x = torch.tensor(np.concatenate(data, axis=1))
    mean = x.mean((0, 1))
    scale = x.std((0, 1)).clamp_min(0.01)
    x = (x - mean) / scale
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(x.shape[-1], 32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(steps):
            z = net(x[:, torch.randint(x.shape[1], (512,))])
            loss = F.softplus(z[0]).mean() + F.softplus(-z[1]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()

    @torch.no_grad()
    def field(image):
        logits = net((torch.tensor(features(image)) - mean) / scale)
        return cv.resize(logits[:, :, 0].sigmoid().numpy(), image.shape[1::-1])

    return field


def groups(mask):
    _, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(mask))
    return labels, stats[1:, -1]


@dataclass
class MaterialExtent:
    field: object
    support: np.ndarray
    nearby: np.ndarray
    edge: np.ndarray
    other: np.ndarray
    retreat: float = 0.0
    spill: int = 0
    core: int = 0
    hole: int = 0

    def parameters(self):
        return {
            "support": int(self.support.sum()),
            "retreat": self.retreat,
            "spill": self.spill,
            "core": self.core,
            "hole": self.hole,
        }

    @classmethod
    def learn(cls, images, validation, part, other, seed, *, narrow=False):
        sample = images[:: max(2, len(images) // 70)]
        field = train(sample, part, seed, narrow=narrow)
        if field is None:
            return None
        normal = np.stack([field(im) for im in sample])
        margin = np.ones((31, 31), "uint8")
        support = (normal.mean(0) > 0.5) & (cv.dilate(np.uint8(part), margin) > 0)
        support = (
            cv.morphologyEx(
                np.uint8(support), cv.MORPH_CLOSE, np.ones((15, 15), "uint8")
            )
            > 0
        )
        edge = support & (cv.erode(np.uint8(support), np.ones((3, 3), "uint8")) == 0)
        if not edge.any():
            return None
        model = cls(
            field, support, cv.dilate(np.uint8(support), margin) > 0, edge, other
        )
        inside = distance(support) > 15
        for split in (normal, (field(im) for im in validation)):
            for response in split:
                observed = response > 0.5
                if not model.retained(observed):
                    return None
                model.retreat = max(
                    model.retreat, float(np.median(model.gaps(observed)))
                )
                _, sizes = groups(observed & other)
                model.spill = max(model.spill, int(sizes.max(initial=0)))
                _, sizes = groups((response > 0.99) & other)
                model.core = max(model.core, int(sizes.max(initial=0)))
                _, sizes = groups((response < 0.5) & inside)
                model.hole = max(model.hole, int(sizes.max(initial=0)))
        return model

    def retained(self, observed):
        return observed[self.support].mean() > 0.5

    def gaps(self, observed):
        return distance(~(observed & self.nearby))[self.edge]

    def predict(self, image):
        observed = self.field(image) > 0.5
        if not self.retained(observed):
            return None
        labels, sizes = groups(observed & self.other)
        large = np.flatnonzero(sizes > self.spill)
        if len(large):
            return np.isin(labels, large + 1), "material_spill"
        if np.quantile(self.gaps(observed), 0.25) > self.retreat:
            return self.support & ~observed, "material_retreat"
        return None

    def detail(self, image):
        """Recover smaller isolated violations when the primary checks are silent."""
        response = self.field(image)
        if not self.retained(response > 0.5):
            return None
        peaks, sizes = groups((response > 0.99) & self.other)
        large = np.flatnonzero(sizes > self.core)
        if len(large):
            labels, _ = groups((response > 0.5) & self.other)
            ids = np.unique(labels[np.isin(peaks, large + 1)])
            return np.isin(labels, ids), "material_spill"
        labels, sizes = groups((response < 0.5) & (distance(self.support) > 15))
        large = np.flatnonzero(sizes > self.hole)
        if len(large):
            return np.isin(labels, large + 1), "material_gap"
        return None
