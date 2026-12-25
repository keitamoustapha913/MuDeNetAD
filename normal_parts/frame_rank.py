"""Learn whether a frame moved with its detail from normal crops and offsets."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def view(image, center, motion):
    """Match the atlas crop origin and hide the learned interior before pooling."""
    x, y = center
    size = tuple((2 * motion.half).astype(int).tolist())
    crop = cv.getRectSubPix(image, size, (float(x) - 0.5, float(y) - 0.5))
    crop[motion.region] = 0
    return cv.resize(crop, (24, 24), interpolation=cv.INTER_AREA)


def examples(images, poses, motion, seed):
    rng = np.random.default_rng(seed)
    for image, p in zip(images, poses, strict=True):
        offsets = rng.integers(-motion.radius, motion.radius + 1, (12, 2))
        yield np.stack(
            [view(image, p, motion), *[view(image, p + d, motion) for d in offsets]]
        )


@dataclass
class FrameRank:
    net: nn.Module
    samples: int

    @classmethod
    def learn(cls, images, poses, motion, seed, *, steps=400):
        if motion.radius < 1 or motion.region.all() or not len(poses):
            return None
        crops = np.stack(list(examples(images, poses, motion, seed)))
        x = torch.tensor(crops, dtype=torch.float).flatten(2) / 128 - 1
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(
                nn.Linear(x.shape[2], 64),
                nn.SiLU(),
                nn.Linear(64, 32),
                nn.SiLU(),
                nn.Linear(32, 1),
            )
            opt = torch.optim.AdamW(net.parameters(), lr=0.002)
            for _ in range(steps):
                batch = x[torch.randint(len(x), (64,))]
                scores = net(batch).squeeze(-1)
                # Compare crops from the same image to prevent variant shortcuts.
                loss = F.softplus(scores[:, 1:] - scores[:, :1]).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        return cls(net.eval(), len(x))

    @torch.no_grad()
    def scores(self, image, positions, motion):
        crops = np.stack([view(image, p, motion) for p in positions])
        return (
            self.net(torch.tensor(crops, dtype=torch.float).flatten(1) / 128 - 1)
            .numpy()
            .ravel()
        )
