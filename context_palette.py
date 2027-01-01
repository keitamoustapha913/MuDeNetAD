"""Learn color compatibility without product names, positions or proposed parts."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def features(bgr):
    b, g, r = bgr.unbind(-1)
    return torch.stack(((b + g + r) / 192 - 1.5, (b - g) / 16, (r - g) / 16), -1)


@torch.random.fork_rng(devices=[])
def fit(bank, seed, steps=1100):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(3, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(steps):
        x = bank[torch.randint(len(bank), (1024,))].float()
        scale = 2 ** (torch.rand(len(x), 1) * 5 + 1)
        fake = (x + torch.randn_like(x) * scale).clamp(0, 255)
        real, noise = net(features(torch.cat((x, fake)))).chunk(2)
        loss = F.softplus(real).mean() + F.softplus(-noise).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def palette(net):
    # Use centers of four-level bins on each channel.
    axis = torch.arange(64) * 4 + 1.5
    x = torch.cartesian_prod(axis, axis, axis)
    return (
        torch.cat([net(features(v)) for v in x.split(8192)]).numpy().reshape(64, 64, 64)
    )


def field(table, image):
    b, g, r = cv.split(image >> 2)
    return cv.blur(table[b, g, r], (3, 3))


def sample(images):
    return torch.from_numpy(np.concatenate([im.reshape(-1, 3)[::31] for im in images]))


class PaletteReview:
    """Keep the peak mask only if the photograph has a substantial region."""

    def __init__(self, train, valid, seed):
        from context_region import RegionRule

        self.table = palette(fit(sample(train), seed))
        held = np.stack([field(self.table, x) for x in valid])
        self.rule = RegionRule(held, False)
        self.peak = float(held.max())

    def predict(self, image, shape):
        from context_density import project, select

        f = field(self.table, image)
        if f.max() <= self.peak or not self.rule.predict(f).any():
            return np.zeros(shape, bool)
        return project(select(f, self.peak, self.rule.level), shape)


class PaletteFallback:
    """Apply the shared review only when an inspector has no warning."""

    def __init__(self, inspector, review):
        self.inspector = inspector
        self.review = review

    def predict(self, image, output_shape):
        mask = self.inspector.predict(image, output_shape)
        if mask.any():
            return mask
        return self.review.predict(image, output_shape)
