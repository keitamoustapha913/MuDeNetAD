"""Learn an alignment score from the common region of intact component pairs."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .paired_direction import sample


def options(image, row, radius, end):
    angles = np.broadcast_to(np.arange(0, 360, 3), (2, 120))
    views, grid = sample(image, row[:2], radius, angles, compact=False)
    # Pool the common span only. Pixels beyond the short mode cannot vote.
    raw = views[:, :, :, :end]
    features = cv.resize(
        np.ascontiguousarray(raw).reshape(-1, end),
        (16, 2 * 120 * 7),
        interpolation=cv.INTER_AREA,
    )
    return (
        torch.from_numpy(features.reshape(2, 120, 7, 16)).float() / 128 - 1,
        views,
        grid,
    )


class AxisRank(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(112, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.body(x.flatten(2)).squeeze(-1)

    @classmethod
    def learn(cls, train, rows, pose, end, selected, seed):
        data = []
        targets = []
        for image, row, keep in zip(train, rows, selected, strict=True):
            if not keep:
                continue
            _, grid, _ = pose.observe(image, row)
            delta = grid[:, 0, -1] - grid[:, 0, 0]
            target = (
                np.rint(np.rad2deg(np.arctan2(delta[:, 1], delta[:, 0])) / 3).astype(
                    int
                )
                % 120
            )
            data.append(options(image, row, pose.radius, end)[0])
            targets.append(target)
        x = torch.cat(data)
        y = torch.from_numpy(np.concatenate(targets))
        torch.manual_seed(seed)
        model = cls()
        opt = torch.optim.AdamW(model.parameters(), lr=0.004)
        for i in range(300):
            idx = torch.randint(len(x), (24,))
            batch = x[idx]
            if i % 2:
                batch = batch.flip(-2)
            offset = (torch.arange(120) - y[idx, None] + 60) % 120 - 60
            target = (-0.5 * offset.float().square()).softmax(1)
            loss = nn.functional.cross_entropy(model(batch), target)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return model.eval()

    @torch.no_grad()
    def observe(self, image, row, radius, end):
        x, views, grid = options(image, row, radius, end)
        scores = self(x) + self(x.flip(-2))
        idx = np.arange(len(x)), scores.argmax(1).numpy()
        return views[idx], grid[idx]
