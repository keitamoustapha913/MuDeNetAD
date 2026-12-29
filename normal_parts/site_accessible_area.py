"""Learn an image-dependent workspace for freely moving inventory."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .site_enclosure import bounds, enclosure, frame
from .site_free_space import inputs
from .site_partial_component import broad_warning, candidates


def features(images):
    x = inputs(images)
    h, w = x.shape[-2:]
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij"
    )
    return torch.cat([x, torch.stack([yy, xx])[None].expand(len(x), -1, -1, -1)], 1)


def fit(images, frames, margins, seed, steps=350):
    x = features(images)
    h, w = x.shape[-2:]
    masks = []
    for im, geometry in zip(images, frames, strict=True):
        mask = enclosure(im.shape[:2], geometry, margins)
        if mask is None:
            return None
        masks.append(cv.resize(mask.astype("f"), (w, h), interpolation=cv.INTER_AREA))
    y = torch.from_numpy(np.stack(masks))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Conv2d(5, 12, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(12, 12, 3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv2d(12, 12, 3, padding=4, dilation=4),
            nn.SiLU(),
            nn.Conv2d(12, 1, 1),
        ).to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(model.parameters(), lr=0.006)
        for _ in range(steps):
            ids = torch.randint(len(x), (4,))
            pred = model(x[ids])[:, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(pred, y[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


@dataclass
class AccessibleArea:
    margins: np.ndarray
    net: nn.Module | None

    @classmethod
    def learn(cls, mobile, train, seed, learned=True):
        if mobile.space is None or not len(train):
            return None
        frames = [frame(im) for im in train]
        if any(f is None for f in frames):
            return None
        sizes = np.stack([f[2] for f in frames])
        if (sizes.std(0) > 0.1 * sizes.mean(0)).any():
            return None
        compact = mobile.compact
        pop = compact.population
        rows, _ = candidates(compact, train)
        points = [row[row[:, 0] > pop.cutoff, 1:] for row in rows[:, : pop.count]]
        if any(not len(p) for p in points):
            return None
        margins = bounds(frames, points, 2 * pop.radius)
        net = fit(train, frames, margins, seed) if learned else None
        if learned and net is None:
            return None
        return cls(margins, net)

    @torch.no_grad()
    def predict(self, mobile, image, prior):
        if not broad_warning(mobile.compact, prior):
            return prior
        shape = prior.shape
        logits = mobile.space.model(inputs([image]))[0].numpy()
        old, taken = (cv.resize(a, shape[::-1]) > 0 for a in logits)
        if not np.array_equal(prior, old & ~taken):
            return prior
        if self.net is None:
            geometry = frame(image)
            if geometry is None:
                return prior
            area = enclosure(shape, geometry, self.margins)
            if area is None:
                return prior
        else:
            field = self.net(features([image]))[0, 0].numpy()
            area = cv.resize(field, shape[::-1]) > 0
        result = area & ~taken
        return result if result.any() else prior
