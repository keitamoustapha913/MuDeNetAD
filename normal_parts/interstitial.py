"""Learn the color of visible material around movable components."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def observations(image, rows, kinds):
    """Describe each location relative to its two closest component interiors."""
    y, x = np.mgrid[: image.shape[0] : 4, : image.shape[1] : 4]
    u, v, radius = rows.T[:, :, None, None]
    dx, dy = (x - u) / radius, (y - v) / radius
    distances = np.hypot(dx, dy)
    nearest = distances.argmin(0)
    index = (nearest, *np.indices(nearest.shape))
    second = np.partition(distances, 1, axis=0)[1]
    b, g, r = cv.split(cv.blur(image.astype("f"), (7, 7))[::4, ::4] / 255)
    return np.float32(
        np.dstack(
            [
                x / image.shape[1],
                y / image.shape[0],
                dx[index],
                dy[index],
                distances[index],
                second,
                kinds[nearest],
                (b + g + r) / 3,
                5 * (r - g),
                5 * (g - b),
            ]
        )
    )


class GapColor(nn.Module):
    def __init__(self, relative=True):
        super().__init__()
        self.relative = relative
        self.net = nn.Sequential(
            nn.Linear(8, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 4)
        )

    def forward(self, x):
        context = x[..., :8]
        if not self.relative:
            context = context.clone()
            context[..., 2:7] = 0
        mean, log_scale = self.net(context).chunk(2, -1)
        log_scale = log_scale.clamp_min(-5)
        return (x[..., 8:] - mean) * (-log_scale).exp(), log_scale

    @classmethod
    def learn(cls, samples, seed, *, relative=True, steps=3000):
        rng = np.random.default_rng(seed)
        points = []
        for image, rows, kinds in samples:
            data = observations(image, rows, kinds)
            around = data[(data[..., 4] > 0.94) & (data[..., 4] < 1.8)]
            if len(around):
                points.append(around[rng.integers(len(around), size=2000)])
        if not points:
            return None
        x = torch.tensor(np.concatenate(points))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = cls(relative)
            opt = torch.optim.AdamW(model.parameters(), lr=0.004)
            for _ in range(steps):
                residual, log_scale = model(x[torch.randint(len(x), (1024,))])
                loss = (0.5 * residual.square() + log_scale).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        return model.eval()

    @torch.no_grad()
    def field(self, image, rows, kinds, part):
        data = observations(image, rows, kinds)
        mask = (data[..., 4] > 1.08) & (data[..., 4] < 1.8) & part[::4, ::4]
        residual = self(torch.from_numpy(data))[0].numpy()
        residual[~mask] = 0
        return np.abs(cv.blur(residual.clip(-8, 8), (7, 7)))

    def calibrate(self, fields):
        peaks = [field.max((0, 1)) for field in fields]
        self.limit = (
            np.maximum(1, np.max(peaks, axis=0)) if peaks else np.full(2, np.inf)
        )

    def project(self, field, shape):
        score = (field / self.limit).max(2)
        _, labels = cv.connectedComponents(np.uint8(score > 0.5))
        mask = np.isin(labels, np.unique(labels[score > 1]))
        return np.float32(mask.repeat(4, 0).repeat(4, 1)[: shape[0], : shape[1]])
