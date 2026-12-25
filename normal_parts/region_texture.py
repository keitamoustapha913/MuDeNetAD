"""Learn local texture from patches centered inside discovered regions."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .material_extent import distance, groups


def tensor(images):
    return (torch.from_numpy(images).permute(0, 3, 1, 2).float() - 128) / 64


def train(images, target, donor, seed, *, steps=1200):
    """Distinguish two regions using only 17 by 17 patches, without coordinates."""
    sites = []
    for part in (target, donor):
        y, x = np.indices(part.shape)
        interior = (y >= 8) & (x >= 8) & (y < len(part) - 8) & (x < part.shape[1] - 8)
        sites.append(np.argwhere((distance(part) > 13) & interior))
    if any(not len(s) for s in sites):
        return None
    data = np.stack(images)
    dy, dx = np.mgrid[-8:9, -8:9]
    rng = np.random.default_rng(seed)
    labels = torch.arange(2).repeat_interleave(64).float()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Conv2d(3, 24, 3),
            nn.BatchNorm2d(24),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, 2),
            nn.BatchNorm2d(24),
            nn.SiLU(),
            nn.AvgPool2d(7, 2),
            nn.Conv2d(24, 32, 1),
            nn.SiLU(),
            nn.Conv2d(32, 1, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.003)
        for _ in range(steps):
            y, x = np.concatenate([s[rng.integers(len(s), size=64)] for s in sites]).T
            row = rng.integers(len(images), size=(128, 1, 1))
            batch = data[row, y[:, None, None] + dy, x[:, None, None] + dx]
            logits = net(tensor(batch)).flatten()
            loss = nn.functional.binary_cross_entropy_with_logits(logits, labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()

    @torch.no_grad()
    def field(image):
        # The first receptive field is centered at (0, 0), then every fourth pixel.
        padded = cv.copyMakeBorder(image, 8, 11, 8, 11, cv.BORDER_REFLECT)
        logits = net(tensor(padded[None]))[0, 0].numpy()
        return cv.warpAffine(
            logits,
            np.float32([[4, 0, 0], [0, 4, 0]]),
            image.shape[1::-1],
            borderMode=cv.BORDER_REPLICATE,
        )

    return field


@dataclass
class RegionTexture:
    field: object
    interior: np.ndarray
    limit: int = 0

    @classmethod
    def learn(cls, images, validation, target, donor, seed, *, steps=1200):
        sample = images[:: max(2, len(images) // 70)]
        field = train(sample, target, donor, seed, steps=steps)
        if field is None:
            return None
        model = cls(field, distance(target) > 13)
        for split in (sample, validation):
            for image in split:
                _, sizes = model.cores(field(image))
                model.limit = max(model.limit, int(sizes.max(initial=0)))
        return model

    def cores(self, logits):
        return groups((logits > 4.6) & self.interior)

    def predict(self, image, *, seed=None):
        logits = self.field(image)
        peaks, sizes = self.cores(logits)
        large = np.flatnonzero(sizes > self.limit)
        if not len(large):
            return None
        labels, _ = groups((logits > 0) & self.interior)
        ids = np.unique(labels[np.isin(peaks, large + 1)])
        return np.isin(labels, ids)
